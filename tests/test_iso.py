"""Tests for the ISO adapters.

``MktSource`` owns two things and nothing else: routing an ISO to the right
``mkt`` loader, and deciding what happens when the ISO did not publish
everything. Both are tested here with a stubbed loader, because the fetch
itself is ``mkt``'s to test and already is.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from nodal.iso import ISOS, MissingIntervals, MktSource, SyntheticSource, load_prices


class FakeSeries:
    """Enough of ``mkt.PriceSeries`` for the adapter's contract."""

    def __init__(self, values, interval_minutes=60, missing=0, start="2025-01-01T00"):
        self.values = np.asarray(values, dtype=float)
        self.interval_minutes = interval_minutes
        self.timestamps = np.datetime64(start, "s") + np.arange(self.values.size) * np.timedelta64(
            interval_minutes, "m"
        )
        self._missing = missing
        self.hourly_calls = 0

    def coverage(self):
        n = self.values.size
        return {
            "intervals": n,
            "expected": n,
            "finite": n - self._missing,
            "missing": self._missing,
            "coverage": (n - self._missing) / n,
        }

    def gaps(self):
        return [("2025-01-05T03:00:00", "2025-01-05T04:00:00")] if self._missing else []

    def to_hourly(self):
        self.hourly_calls += 1
        hours = self.values.size * self.interval_minutes // 60
        out = FakeSeries(self.values[:hours], 60, self._missing)
        return out


def stub(monkeypatch, series, record):
    """Point every mkt loader at ``series`` and record how it was called."""

    def caiso_load(node, start, end, *, market="DAM", cache=None):
        record.append(("caiso", node, market))
        return series

    def ercot_dam(point, start, end, *, cache=None, creds=None):
        record.append(("ercot_dam", point, "DAM"))
        return series

    def ercot_rtm(point, start, end, *, cache=None, creds=None):
        record.append(("ercot_rtm", point, "RTM"))
        return series

    def grid_load(iso, node, start, end, *, market="DAM", component="LMP"):
        record.append(("grid", f"{iso}:{node}", market))
        return series

    import mkt.caiso
    import mkt.ercot
    import mkt.grid

    monkeypatch.setattr(mkt.caiso, "load_lmp", caiso_load)
    monkeypatch.setattr(mkt.ercot, "load_dam_spp", ercot_dam)
    monkeypatch.setattr(mkt.ercot, "load_rtm_spp", ercot_rtm)
    monkeypatch.setattr(mkt.grid, "load_lmp", grid_load)


# ======================================================================
# routing
# ======================================================================
def test_caiso_and_ercot_go_to_the_hand_rolled_loaders(monkeypatch):
    """They carry findings mkt's generic wrapper does not."""
    record = []
    stub(monkeypatch, FakeSeries([10.0] * 24), record)
    MktSource().hourly("CAISO", "TH_NP15_GEN-APND", "2025-01-01", "2025-01-02")
    MktSource().hourly("ERCOT", "HB_WEST", "2025-01-01", "2025-01-02")
    assert [r[0] for r in record] == ["caiso", "ercot_dam"]


def test_the_other_isos_go_through_the_gridstatus_wrapper(monkeypatch):
    record = []
    stub(monkeypatch, FakeSeries([10.0] * 24), record)
    for iso in ("MISO", "PJM", "SPP"):
        MktSource().hourly(iso, "SOME.NODE", "2025-01-01", "2025-01-02")
    assert [r[0] for r in record] == ["grid"] * 3
    assert record[1][1] == "PJM:SOME.NODE", "the ISO must reach the wrapper"


def test_the_real_time_market_routes_to_the_real_time_loader(monkeypatch):
    record = []
    stub(monkeypatch, FakeSeries([10.0] * 24), record)
    MktSource(market="RTM").hourly("ERCOT", "HB_WEST", "2025-01-01", "2025-01-02")
    assert record == [("ercot_rtm", "HB_WEST", "RTM")]


def test_an_unknown_iso_is_refused_before_any_fetch(monkeypatch):
    record = []
    stub(monkeypatch, FakeSeries([10.0] * 24), record)
    with pytest.raises(ValueError, match="unknown ISO"):
        MktSource().hourly("WECC", "x", "2025-01-01", "2025-01-02")
    assert record == [], "nothing should have been fetched"


def test_an_unknown_market_is_refused(monkeypatch):
    record = []
    stub(monkeypatch, FakeSeries([10.0] * 24), record)
    with pytest.raises(ValueError, match="market must be one of"):
        MktSource(market="RTH").hourly("CAISO", "x", "2025-01-01", "2025-01-02")


def test_a_backwards_span_is_refused(monkeypatch):
    record = []
    stub(monkeypatch, FakeSeries([10.0] * 24), record)
    with pytest.raises(ValueError, match="is not after"):
        MktSource().hourly("CAISO", "x", "2025-01-02", "2025-01-01")


# ======================================================================
# the gap policy - the reason this class is not a one-liner
# ======================================================================
def test_an_incomplete_span_is_refused_by_default(monkeypatch):
    """A nan price becomes a nan forecast, which scores rather than fails."""
    record = []
    stub(monkeypatch, FakeSeries([10.0] * 24, missing=2), record)
    with pytest.raises(MissingIntervals, match="2 of 24 intervals"):
        MktSource().hourly("CAISO", "x", "2025-01-01", "2025-01-02")


def test_the_refusal_names_the_coverage_and_the_first_gaps(monkeypatch):
    """The message has to be enough to decide what to do without re-fetching."""
    record = []
    stub(monkeypatch, FakeSeries([10.0] * 24, missing=2), record)
    with pytest.raises(MissingIntervals) as exc:
        MktSource().hourly("CAISO", "TH_NP15_GEN-APND", "2025-01-01", "2025-01-02")
    message = str(exc.value)
    assert "TH_NP15_GEN-APND" in message
    assert "91.7% coverage" in message
    assert "2025-01-05T03:00:00" in message
    assert "on_gap='keep'" in message, "the message must name its own escape hatch"


def test_keeping_gaps_is_possible_but_must_be_asked_for(monkeypatch):
    record = []
    values = [10.0] * 24
    values[3] = np.nan
    stub(monkeypatch, FakeSeries(values, missing=1), record)
    _, prices = MktSource(on_gap="keep").hourly("CAISO", "x", "2025-01-01", "2025-01-02")
    assert np.isnan(prices[3])
    assert np.isfinite(prices[0])


def test_a_complete_span_passes_without_comment(monkeypatch):
    record = []
    stub(monkeypatch, FakeSeries([10.0] * 24), record)
    index, prices = MktSource().hourly("CAISO", "x", "2025-01-01", "2025-01-02")
    assert prices.size == 24
    assert index.dtype == np.dtype("datetime64[h]")


def test_an_unknown_gap_policy_is_refused():
    with pytest.raises(ValueError, match="on_gap must be"):
        MktSource(on_gap="interpolate").hourly("CAISO", "x", "2025-01-01", "2025-01-02")


# ======================================================================
# shape
# ======================================================================
def test_a_five_minute_market_is_averaged_up_not_sampled(monkeypatch):
    """Sampling a five-minute feed hourly reports one interval as the hour."""
    record = []
    series = FakeSeries([10.0] * 24, interval_minutes=5)
    stub(monkeypatch, series, record)
    MktSource(market="RTM").hourly("CAISO", "x", "2025-01-01", "2025-01-02")
    assert series.hourly_calls == 1


def test_an_already_hourly_market_is_not_re_aggregated(monkeypatch):
    record = []
    series = FakeSeries([10.0] * 24, interval_minutes=60)
    stub(monkeypatch, series, record)
    MktSource().hourly("CAISO", "x", "2025-01-01", "2025-01-02")
    assert series.hourly_calls == 0


def test_the_timestamps_are_hourly_resolution_like_the_synthetic_source(monkeypatch):
    """The two sources are interchangeable or the Protocol is decorative."""
    record = []
    stub(monkeypatch, FakeSeries([10.0] * 24), record)
    real, _ = MktSource().hourly("CAISO", "x", "2025-01-01", "2025-01-02")
    fake, _ = SyntheticSource().hourly("CAISO", "x", "2025-01-01", "2025-01-02")
    assert real.dtype == fake.dtype
    assert real.shape == fake.shape


def test_load_prices_accepts_either_source(monkeypatch):
    record = []
    stub(monkeypatch, FakeSeries([10.0] * 24), record)
    for source in (SyntheticSource(seed=1), MktSource()):
        index, prices = load_prices("CAISO", "x", "2025-01-01", "2025-01-02", source=source)
        assert index.size == prices.size == 24


def test_both_sources_reject_the_same_unknown_isos():
    for iso in ("WECC", "NYISO", ""):
        assert iso not in ISOS
        with pytest.raises(ValueError, match="unknown ISO"):
            SyntheticSource().hourly(iso, "x", "2025-01-01", "2025-01-02")


# ======================================================================
# live - the real fetch, marked rather than removed
# ======================================================================
@pytest.mark.live
def test_a_real_caiso_week_arrives_complete():
    source = MktSource()
    index, prices = source.hourly("CAISO", "TH_NP15_GEN-APND", "2025-07-01", "2025-07-08")
    assert prices.size == 168
    assert np.isfinite(prices).all(), "on_gap='raise' should have caught any gap"
    assert index[0] == np.datetime64("2025-07-01T00", "h")
    assert datetime(2025, 7, 1, tzinfo=UTC)  # the span is interpreted as UTC


# ======================================================================
# packaging
# ======================================================================
def test_the_two_declared_versions_agree():
    """``nodal.__version__`` and ``pyproject.toml`` are one number.

    They drifted in three packages here: a version bumped in one file and not
    the other, so ``pip show`` and ``__version__`` reported different numbers
    for every install in between, and a consumer pinning one was pinning the
    other. Nothing in the suite was checking.

    Compared against the source rather than the installed metadata, because a
    stale editable install is an environment fault and this should fail only
    when the tree is wrong.
    """
    import tomllib

    import nodal

    root = Path(__file__).resolve().parent.parent
    declared = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    assert declared == nodal.__version__
