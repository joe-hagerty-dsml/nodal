"""Regressions for defects that passed the rest of the suite."""

import numpy as np
import pytest
from filt import ScenarioSet

from nodal.features import calendar_features, lagged
from nodal.iso import SyntheticSource, load_prices
from nodal.models.seasonal import HourOfWeekProfile, hour_of_week

# 2024-01-01 was a Monday, so a week from here labels every weekday
# unambiguously without needing a calendar library in the test.
WEEK = np.arange("2024-01-01T00", "2024-01-08T00", dtype="datetime64[h]")
WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


# ======================================================================
# calendar encodings
# ======================================================================
def test_day_of_week_is_monday_zero():
    """The epoch was a Thursday, which is weekday 3 - not 4.

    The off-by-one survived because it still produces a clean 0..6 cycle; it
    just starts the week on Sunday. Nothing in the package reads ``dow`` as a
    label, so the only visible symptom was ``is_weekend``.
    """
    dow = calendar_features(WEEK)["dow"]
    assert [int(dow[d * 24]) for d in range(7)] == [0, 1, 2, 3, 4, 5, 6]


def test_is_weekend_is_saturday_and_sunday():
    """Not Friday and Saturday, which is what Sunday-zero indexing gives."""
    features = calendar_features(WEEK)
    weekend = {WEEKDAY_NAMES[d] for d in range(7) if features["is_weekend"][d * 24] == 1.0}
    assert weekend == {"Sat", "Sun"}


def test_hour_of_week_starts_on_monday_midnight():
    """Documented as Monday 00:00 = 0; the shift used made it Sunday 00:00."""
    how = hour_of_week(WEEK)
    assert how[0] == 0
    assert how[13] == 13
    assert how[-1] == 167
    assert sorted(how.tolist()) == list(range(168))


def test_hour_of_week_profile_is_unaffected_by_the_label_shift():
    """The partition was always right, which is why nothing else broke.

    Worth pinning: the fix moves bucket *labels*, so transform/inverse must
    still round-trip exactly and the de-seasonalized residual must be
    identical to what it was.
    """
    rng = np.random.default_rng(0)
    y = 40.0 + 10.0 * np.sin(2 * np.pi * np.arange(168) / 24) + rng.normal(0, 2, 168)
    profile = HourOfWeekProfile().fit(y, WEEK)
    assert np.allclose(profile.inverse(profile.transform(y, WEEK), WEEK), y)


def test_lagged_never_looks_forward():
    x = np.arange(10.0)
    out = lagged(x, [1, 3])
    assert np.isnan(out[0, 0]) and np.isnan(out[2, 1])
    assert out[5, 0] == 4.0 and out[5, 1] == 2.0
    with pytest.raises(ValueError, match="no peeking"):
        lagged(x, [0])


# ======================================================================
# synthetic price source
# ======================================================================
@pytest.mark.parametrize(
    ("start", "end", "hours"),
    [
        ("2024-01-01", "2024-01-08", 168),
        ("2024-01-01", "2024-02-01", 744),
        ("2024-03-01", "2024-03-02", 24),
    ],
)
def test_synthetic_source_honours_the_requested_window(start, end, hours):
    """A dead ``if False`` branch pinned every request to 90 days.

    The expression computing the span from ``start`` and ``end`` was there,
    disabled, with ``24 * 90`` as the live arm - so a request for a year
    returned a quarter and said nothing about it.
    """
    index, prices = load_prices("ERCOT", "HB_WEST", start, end)
    assert prices.size == hours
    assert index[0] == np.datetime64(start, "h")
    assert index[-1] == np.datetime64(end, "h") - np.timedelta64(1, "h")


def test_synthetic_source_rejects_a_backwards_window():
    with pytest.raises(ValueError, match="not after"):
        SyntheticSource().hourly("ERCOT", "HB_WEST", "2024-02-01", "2024-01-01")


# ======================================================================
# regime metadata
# ======================================================================
def test_scarce_share_is_zero_when_no_path_enters_the_high_regime():
    """``states == states.max()`` inverts exactly when it matters.

    With every path in the calm regime the max is 0, so the old expression
    matched every period and reported a forecast with no scarcity at all as
    100% scarce.
    """
    from nodal.models.regime import RegimeSwitchingAR

    index = np.arange("2024-01-01T00", "2024-02-15T00", dtype="datetime64[h]")
    rng = np.random.default_rng(3)
    # A calm series: one regime, so the fitted high state is never visited in
    # a short forward simulation.
    y = 40.0 + 6.0 * np.sin(2 * np.pi * np.arange(index.size) / 24) + rng.normal(0, 1.5, index.size)
    model = RegimeSwitchingAR().fit(y, index)
    horizon_index = index[:24]
    forecast = model.predict(24, horizon_index, n_scenarios=50)

    _, states = model.simulate(24, 50)
    scarce = model.model.n_states - 1
    expected = float((states == scarce).mean())
    assert forecast.meta["scarce_share"] == pytest.approx(expected)
    assert 0.0 <= forecast.meta["scarce_share"] <= 1.0
    if not (states == scarce).any():
        assert forecast.meta["scarce_share"] == 0.0


def test_regime_probability_demands_the_index_it_was_fitted_with():
    """Silently passing ``None`` into a fitted seasonal profile is not usable."""
    from nodal.models.regime import RegimeSwitchingAR

    index = np.arange("2024-01-01T00", "2024-02-15T00", dtype="datetime64[h]")
    rng = np.random.default_rng(4)
    y = 40.0 + 8.0 * np.sin(2 * np.pi * np.arange(index.size) / 24) + rng.normal(0, 3, index.size)
    model = RegimeSwitchingAR().fit(y, index)
    with pytest.raises(ValueError, match="timestamp index"):
        model.regime_probability(y)
    assert model.regime_probability(y, index).shape == (index.size,)


# ======================================================================
# harness
# ======================================================================
def test_index_aware_models_are_fitted_with_their_index():
    """The signature is inspected, not probed by catching ``TypeError``.

    A ``TypeError`` raised inside a two-argument ``fit`` is indistinguishable
    from a signature mismatch, so the retry silently refitted the model
    without its index and scored something nobody asked for.
    """
    from nodal.backtest import fit_model

    class NeedsIndex:
        def __init__(self):
            self.index_seen = None

        def fit(self, y, index):
            self.index_seen = index
            return self

    class OneArg:
        def __init__(self):
            self.called = False

        def fit(self, y):
            self.called = True
            return self

    y = np.arange(10.0)
    index = WEEK[:10]
    needs = NeedsIndex()
    fit_model(needs, y, index)
    assert needs.index_seen is index

    one = OneArg()
    fit_model(one, y, index)
    assert one.called


def test_a_typeerror_inside_fit_is_not_swallowed():
    from nodal.backtest import fit_model

    class Broken:
        def fit(self, y, index):
            raise TypeError("a real bug in here")

    with pytest.raises(TypeError, match="a real bug"):
        fit_model(Broken(), np.arange(10.0), WEEK[:10])


def test_evaluate_can_score_a_seasonal_model():
    """It could not before: ``_score_fold`` called a one-argument ``fit``."""
    from nodal.backtest import RollingOrigin, evaluate

    class Seasonal:
        def fit(self, y, index):
            self.level = float(np.median(y))
            return self

        def predict(self, horizon, index, n_scenarios=20):
            rng = np.random.default_rng(0)
            draws = self.level + rng.normal(0, 3, (n_scenarios, horizon))
            return ScenarioSet(draws, index, "USD/MWh")

    index = np.arange("2024-01-01T00", "2024-01-20T00", dtype="datetime64[h]")
    rng = np.random.default_rng(5)
    y = 40.0 + rng.normal(0, 4, index.size)
    out = evaluate(y, Seasonal(), RollingOrigin(horizon=24, initial=168), index)
    assert out["n_folds"] >= 2
    assert np.isfinite(out["crps"])
