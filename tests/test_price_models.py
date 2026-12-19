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
        """Spikes carry most of the total variance, so judge the shape without them.

        The bound is two-sided and calibrated, because the upper half of it is
        the one that caught something. This asserted ``> 0.5`` while the
        fixture's spikes were one-period outliers, and no real CAISO node
        reaches 0.5: measured over two settled years, the calm-hour figure is
        0.286 at NP15, 0.476 at SP15 and 0.262 at PGEB. A fixture more
        seasonal than any real market makes the hour-of-week profile look like
        a better forecaster than it is, which is exactly the error a benchmark
        suite exists to prevent.
        """
        p = HourOfWeekProfile().fit(PRICES, INDEX)
        resid = p.transform(PRICES, INDEX)
        calm = PRICES < np.quantile(PRICES, 0.99)
        explained = 1 - resid[calm].var() / PRICES[calm].var()
        assert 0.20 < explained < 0.60, "outside the range real nodes show"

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
    def test_recovers_the_jump_process_that_is_recoverable(self):
        """Every spike larger than the noise is recovered; the rest cannot be.

        The generator draws spike sizes from an exponential, so a good number
        of them land below the diffusion's own scale and are not detectable by
        any threshold rule - at seed 0, three of the nine are under $10 against
        a robust one-step scale of $3.24. Asserting recovery of all nine would
        be asserting that a classifier can separate a $5 jump from $5 of noise.

        So the target is the detectable subset: at 3.5 sigma, six of the nine
        exceed the threshold and exactly six are found; at 4 sigma, four and
        four. The old form of this test asserted recovery of all nine, which
        passed only because the fixture's spikes were $900 one-period outliers
        that nothing could miss.
        """
        for threshold, expected in ((3.5, 6), (4.0, 4)):
            fit = MeanRevertingJumpDiffusion(jump_threshold=threshold).fit(PRICES, INDEX)
            found = fit.lam * (PRICES.size - 1)
            assert round(found) == expected, f"{threshold} sigma found {found:.1f}"

    def test_the_recovered_jumps_are_the_upward_ones(self):
        """Above 4 sigma every move the classifier keeps is a spike, not noise."""
        s = MeanRevertingJumpDiffusion(jump_threshold=4.0).fit(PRICES, INDEX).summary()
        assert s["upward_share"] > 0.95, "these spikes are all upward"
        # The generator's exponential has mean 30 and the detected ones are its
        # upper tail, so the recovered scale sits well above the mean.
        assert 40 < s["jump_scale"] < 80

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
    def test_finds_two_regimes_ordered_by_mean(self):
        fit = RegimeSwitchingAR().fit(PRICES, INDEX)
        s = fit.summary()
        assert s["converged"]
        assert s["mu"][1] > s["mu"][0], "states are ordered by mean"

    def test_the_volatile_state_is_reported_rather_than_assumed(self):
        """Position does not identify it, so the model has to say which it is.

        States arrive ordered by mean, which resolves label switching and says
        nothing about volatility. Over two settled years of CAISO the two
        orderings disagree at two of three nodes - the volatile regime at NP15
        and SP15 is the *cheaper* state, because in a solar-heavy day-ahead
        market the volatile regime is the midday collapse rather than a
        scarcity event. This test fixes the contract; the module docstring
        carries the measurement.
        """
        fit = RegimeSwitchingAR().fit(PRICES, INDEX)
        s = fit.summary()
        v = s["volatile_state"]
        assert v in (0, 1)
        assert s["sigma"][v] == max(s["sigma"])
        assert s["sigma"][v] > s["sigma"][1 - v], "the two states must differ in volatility"

    def test_the_volatile_regime_is_the_minority_state(self):
        """Calibrated to what real markets show, not to a round number.

        This asserted the volatile state holds under 10% of hours. Measured
        over two settled years it holds 22.8% at NP15, 28.2% at SP15 and 19.4%
        at PGEB, so the old bound was one no real node meets - it passed only
        because the fixture's spikes lasted a single hour each.
        """
        fit = RegimeSwitchingAR().fit(PRICES, INDEX)
        s = fit.summary()
        v = s["volatile_state"]
        assert 0.05 < s["stationary"][v] < 0.40, "outside the range real nodes show"
        assert s["expected_duration_h"][v] < s["expected_duration_h"][1 - v], (
            "the volatile regime should be the shorter-lived one"
        )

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
