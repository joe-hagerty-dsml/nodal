import numpy as np
import pytest

from nodal.backtest import RollingOrigin, evaluate
from nodal.iso import SyntheticSource, load_prices
from nodal.models.baselines import SeasonalNaive


def test_synthetic_source_is_reproducible():
    a = load_prices("ERCOT", "HB_HOUSTON", "2026-01-01", "2026-04-01", SyntheticSource(seed=1))[1]
    b = load_prices("ERCOT", "HB_HOUSTON", "2026-01-01", "2026-04-01", SyntheticSource(seed=1))[1]
    np.testing.assert_allclose(a, b)


def test_unknown_iso_rejected():
    with pytest.raises(ValueError):
        load_prices("NOPE", "X", "2026-01-01", "2026-02-01")


def test_seasonal_naive_repeats_the_season():
    y = np.arange(168 * 2, dtype=float)
    idx = np.arange(24)
    fc = SeasonalNaive(season=168).fit(y).predict(24, idx)
    np.testing.assert_allclose(fc.deterministic(), y[-168:][:24])


def test_evaluate_returns_scores():
    index, prices = load_prices("PJM", "WESTERN HUB", "2026-01-01", "2026-04-01")
    res = evaluate(prices, SeasonalNaive(), RollingOrigin(24, 168 * 2), index, n_scenarios=50)
    assert res["n_folds"] > 5
    assert res["crps"] > 0 and res["pinball_10"] > 0


def test_parallel_evaluation_matches_serial():
    """Folds are independent, so a pool must not change the scores."""
    index, prices = load_prices("CAISO", "TH_SP15", "2026-01-01", "2026-04-01")
    serial = evaluate(prices, SeasonalNaive(), RollingOrigin(24, 168 * 2), index, n_scenarios=30)
    par = evaluate(
        prices, SeasonalNaive(), RollingOrigin(24, 168 * 2), index, n_jobs=4, n_scenarios=30
    )
    assert serial["n_folds"] == par["n_folds"]
    for key in ("crps", "pinball_10", "pinball_90"):
        assert abs(serial[key] - par[key]) < 1e-9
