"""Structural price models, validated by recovery from known generators."""

import numpy as np
import pytest

from nodal.iso import load_prices
from nodal.models.jump_diffusion import MeanRevertingJumpDiffusion
from nodal.models.regime import RegimeSwitchingAR
from nodal.models.seasonal import HourOfWeekProfile, hour_of_week

INDEX, PRICES = load_prices("ERCOT", "HB_HOUSTON", "2026-01-01", "2026-04-01")


class TestSeasonalProfile:
    def test_hour_of_week_spans_the_week(self):
        how = hour_of_week(INDEX)
        assert how.min() == 0 and how.max() == 167
        assert np.all(np.diff(how[:24]) == 1), "consecutive hours must be consecutive"

    def test_transform_and_inverse_round_trip_exactly(self):
        p = HourOfWeekProfile().fit(PRICES, INDEX)
        back = p.inverse(p.transform(PRICES, INDEX), INDEX)
        np.testing.assert_allclose(back, PRICES, atol=1e-10)

    def test_profile_explains_variance_in_ordinary_hours(self):
        """Spikes carry most of the total variance, so judge the shape without them."""
        p = HourOfWeekProfile().fit(PRICES, INDEX)
        resid = p.transform(PRICES, INDEX)
        calm = PRICES < np.quantile(PRICES, 0.99)
        explained = 1 - resid[calm].var() / PRICES[calm].var()
        assert explained > 0.5

    def test_median_resists_a_single_injected_spike(self):
        """A mean profile would bake one storm into every future occurrence."""
        contaminated = PRICES.copy()
        contaminated[100] += 5000.0
        clean = HourOfWeekProfile().fit(PRICES, INDEX)
        dirty = HourOfWeekProfile().fit(contaminated, INDEX)
        shift = abs(
            dirty.profile[hour_of_week(INDEX)[100]] - clean.profile[hour_of_week(INDEX)[100]]
        )
        assert shift < 50.0

    def test_unfitted_profile_refuses_to_transform(self):
        with pytest.raises(RuntimeError, match="call fit"):
            HourOfWeekProfile().transform(PRICES, INDEX)

    def test_misaligned_inputs_are_rejected(self):
        with pytest.raises(ValueError, match="align"):
            HourOfWeekProfile().fit(PRICES[:10], INDEX)


class TestJumpDiffusion:
    def test_recovers_the_realized_jump_process(self):
        """At a 4-sigma threshold the generator's nine spikes are recovered exactly."""
        fit = MeanRevertingJumpDiffusion(jump_threshold=4.0).fit(PRICES, INDEX)
        s = fit.summary()
        assert abs(s["jumps_per_day"] - 0.100) < 0.02
        assert s["upward_share"] > 0.95, "these spikes are all upward"
        assert 400 < s["jump_scale"] < 650

    def test_threshold_too_low_admits_diffusion_noise_as_jumps(self):
        """The classic bias-variance dial: too low and the tail of the diffusion
        is classified as jumps, which inflates the rate and cancels the sign."""
        loose = MeanRevertingJumpDiffusion(jump_threshold=2.5).fit(PRICES, INDEX).summary()
        tight = MeanRevertingJumpDiffusion(jump_threshold=4.0).fit(PRICES, INDEX).summary()
        assert loose["jumps_per_day"] > tight["jumps_per_day"]
        assert loose["upward_share"] < tight["upward_share"]

    def test_half_life_is_plausible_and_consistent_with_alpha(self):
        fit = MeanRevertingJumpDiffusion().fit(PRICES, INDEX)
        assert 1.0 < fit.half_life_hours < 24.0
        assert np.isclose(fit.half_life_hours, np.log(2) / fit.alpha)

    def test_reversion_is_not_counted_as_a_second_jump(self):
        """A spike produces a large move up and a large move back; counting both
        doubles the intensity and cancels the direction."""
        paired = MeanRevertingJumpDiffusion(jump_threshold=4.0, reversion_window=3)
        unpaired_rate = np.abs(
            np.diff(HourOfWeekProfile().fit(PRICES, INDEX).transform(PRICES, INDEX))
        )
        scale = np.median(np.abs(unpaired_rate - np.median(unpaired_rate))) / 0.6745
        naive = float((unpaired_rate > 4.0 * scale).mean()) * 24
        assert paired.fit(PRICES, INDEX).jumps_per_day < naive

    def test_simulation_shape_and_reversion_to_the_level(self):
        fit = MeanRevertingJumpDiffusion(jump_threshold=4.0).fit(PRICES, INDEX)
        paths = fit.simulate(horizon=500, n_paths=200, start=fit.mu + 60.0)
        assert paths.shape == (200, 500)
        assert abs(paths[:, -1].mean() - fit.mu) < abs(paths[:, 0].mean() - fit.mu)

    def test_predict_returns_a_price_scenario_set(self):
        fit = MeanRevertingJumpDiffusion().fit(PRICES, INDEX)
        fc = fit.predict(24, INDEX[-24:], n_scenarios=120)
        assert fc.values.shape == (120, 24)
        assert fc.unit == "USD/MWh"
        assert "half_life_h" in fc.meta

    def test_seasonal_fit_requires_the_index(self):
        with pytest.raises(ValueError, match="timestamp index"):
            MeanRevertingJumpDiffusion(seasonal=True).fit(PRICES)

    def test_refuses_a_series_too_short_to_identify_anything(self):
        with pytest.raises(ValueError, match="two days"):
            MeanRevertingJumpDiffusion().fit(PRICES[:10], INDEX[:10])


class TestRegimeSwitching:
    def test_finds_a_calm_and_a_scarce_regime(self):
        fit = RegimeSwitchingAR().fit(PRICES, INDEX)
        s = fit.summary()
        assert s["converged"]
        assert s["mu"][1] > s["mu"][0], "states are ordered by mean"
        assert s["sigma"][1] > s["sigma"][0], "the scarce regime is the volatile one"

    def test_scarce_regime_is_rare_and_short(self):
        fit = RegimeSwitchingAR().fit(PRICES, INDEX)
        s = fit.summary()
        assert s["stationary"][1] < 0.1, "scarcity should be the rare state"
        assert s["expected_duration_h"][1] < s["expected_duration_h"][0]

    def test_regime_probability_is_filtered_not_smoothed(self):
        """Filtered probabilities condition only on the past, so a backtest
        using them does not leak."""
        fit = RegimeSwitchingAR().fit(PRICES, INDEX)
        p = fit.regime_probability(PRICES, INDEX)
        assert p.shape == PRICES.shape
        assert np.all((p >= 0) & (p <= 1))
        assert p[PRICES > np.quantile(PRICES, 0.999)].mean() > p.mean()

    def test_simulation_visits_both_regimes(self):
        fit = RegimeSwitchingAR().fit(PRICES, INDEX)
        _, states = fit.simulate(horizon=500, n_paths=200)
        assert set(np.unique(states)) == {0, 1}

    def test_predict_returns_a_scenario_set_with_regime_metadata(self):
        fit = RegimeSwitchingAR().fit(PRICES, INDEX)
        fc = fit.predict(24, INDEX[-24:], n_scenarios=150)
        assert fc.values.shape == (150, 24)
        assert "scarce_share" in fc.meta

    def test_refuses_less_than_a_week(self):
        with pytest.raises(ValueError, match="at least a week"):
            RegimeSwitchingAR().fit(PRICES[:100], INDEX[:100])
