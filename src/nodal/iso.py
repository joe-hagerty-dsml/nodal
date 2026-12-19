"""ISO adapters.

Each ISO exposes prices differently; the adapter boundary keeps that mess out
of the models. :class:`SyntheticSource` is reproducible and never touches the
network, which is what the test suite runs against. :class:`MktSource` is the
real one, and it delegates the whole fetch-cache-normalize problem to
:mod:`mkt` rather than solving it a second time here.

Nothing in this module interprets a price. A gap in an ISO's publication
arrives as a gap, and the decision about what to do with it is made once,
visibly, by whoever asked for the data - see :class:`MktSource`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

import numpy as np

ISOS = ("ERCOT", "CAISO", "MISO", "PJM", "SPP")

#: Markets this adapter will ask for. ``DAM`` is hourly everywhere;
#: ``RTM`` is five-minute and is averaged up to the hour, which is what an
#: hourly settlement of it would have been.
MARKETS = ("DAM", "RTM")


class PriceSource(Protocol):
    """Anything that can hand back an hourly price history."""

    def hourly(self, iso: str, node: str, start: str, end: str) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(timestamps, prices)`` in USD/MWh."""
        ...


@dataclass
class SyntheticSource:
    """Reproducible stand-in with the features that matter: daily shape,
    weekly seasonality, mean reversion, and rare upward spikes **that decay**.

    That last word is the whole point, and it was wrong until 0.3. Spikes used
    to be added to the price after the mean-reverting state was built, which
    made them one-period additive outliers: present in full for an hour, gone
    completely the next. That is precisely the "heavy-tailed i.i.d.
    innovations" alternative that
    :mod:`nodal.models.jump_diffusion` opens by arguing is useless, so the
    fixture contradicted the premise of the model it was the test data for -
    and every test that fitted a jump model to this series was measuring
    behavior no market has.

    Measured against two settled years of CAISO day-ahead at three nodes: an
    hour after a jump, 1.14 to 1.25 of it is still there, and six hours after,
    0.86 to 0.95. The old fixture read 1.00 then 0.00 - the jump was simply
    gone. It now reads 0.99 then 0.75, because spikes enter the state and decay
    with it.

    Parameters
    ----------
    spike_rate:
        Hourly probability of a spike.
    spike_size:
        Mean of the exponential the spike size is drawn from. Dropped from 900
        to 30 in 0.3, because the two numbers mean different things: 900 was a
        one-period outlier standing in for a scarcity print, and as a shock to
        a persistent state the same number stays above the jump-detection
        threshold for about thirty hours, so one spike is recovered as ten.

        Calibrated instead against the measured ratio of jump size to residual
        scale: about 4 at these CAISO nodes, 7 here, against 300 before.
    persistence:
        AR(1) coefficient of the residual state. Also the rate a spike decays
        at, because a spike is a shock to that state. At 0.95 a jump keeps 87%
        of itself after an hour, and the fitted residual half-life is 12 h
        against the 5.6 to 9.1 h these nodes show.
    """

    seed: int = 0
    spike_rate: float = 0.004
    spike_size: float = 30.0
    persistence: float = 0.95

    def hourly(self, iso: str, node: str, start: str, end: str) -> tuple[np.ndarray, np.ndarray]:
        """Hourly prices spanning ``[start, end)``.

        >>> idx, p = SyntheticSource().hourly("ERCOT", "HB_WEST", "2024-01-01", "2024-01-08")
        >>> p.size, str(idx[-1])
        (168, '2024-01-07T23')
        """
        if iso.upper() not in ISOS:
            raise ValueError(f"unknown ISO {iso!r}; expected one of {ISOS}")
        rng = np.random.default_rng(self.seed)
        begin = np.datetime64(start, "h")
        finish = np.datetime64(end, "h")
        n = int((finish - begin) / np.timedelta64(1, "h"))
        if n < 1:
            raise ValueError(f"end {end!r} is not after start {start!r}")
        t = np.arange(n)
        daily = 12.0 * np.sin(2 * np.pi * (t % 24) / 24 - 1.2)
        weekly = 4.0 * np.sin(2 * np.pi * (t % 168) / 168)
        level = 35.0
        # Drawn before the loop rather than inside it, so the stream does not
        # depend on the branch taken and a seed keeps meaning one series.
        hits = rng.random(n) < self.spike_rate
        sizes = rng.exponential(self.spike_size, n)
        noise = np.zeros(n)
        for i in range(1, n):  # Ornstein-Uhlenbeck style mean reversion
            noise[i] = self.persistence * noise[i - 1] + rng.normal(0, 3.0)
            # The spike is a shock to the state, not a number added to the
            # price afterwards. See the class docstring: the difference is
            # whether a spike reverts or simply vanishes.
            if hits[i]:
                noise[i] += sizes[i]
        prices = level + daily + weekly + noise
        index = begin + t * np.timedelta64(1, "h")
        return index, prices


class MissingIntervals(ValueError):
    """An ISO did not publish part of the requested span."""


@dataclass
class MktSource:
    """Real prices, through :mod:`mkt`.

    ``mkt`` owns the fetch, the cache, the window splitting and the
    normalization; this class owns only the routing and the gap policy. The
    split matters because four libraries in this suite read the same prices,
    and a second normalization here would be a second set of conventions for
    a backtest to disagree about.

    Routing follows ``mkt``'s own two tiers: CAISO and ERCOT go to the
    hand-rolled loaders, which carry findings a generic adapter would lose;
    MISO, PJM and SPP go through its ``gridstatus`` wrapper, which needs
    ``pip install 'mkt[grid]'``.

    Parameters
    ----------
    market:
        ``DAM`` for the hourly day-ahead price, or ``RTM`` for five-minute
        real-time averaged up to the hour.
    on_gap:
        What to do when the ISO did not publish every interval.
        ``"raise"`` - the default - reports the coverage and the first gaps
        and stops. ``"keep"`` hands back ``nan`` in those positions.

        The default is a refusal because every model here fits on moments of
        the series. One ``nan`` makes a mean ``nan``, which makes a forecast
        ``nan``, which the leaderboard records as a score rather than as a
        failure - a backtest that silently reports nothing instead of saying
        the data was incomplete. ``"keep"`` exists for a caller who means to
        mask or impute, and that caller should have to say so.
    """

    market: str = "DAM"
    on_gap: str = "raise"
    cache: object | None = None

    def hourly(self, iso: str, node: str, start: str, end: str) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(timestamps, prices)`` in USD/MWh on a complete hourly grid."""
        code = iso.upper()
        if code not in ISOS:
            raise ValueError(f"unknown ISO {iso!r}; expected one of {ISOS}")
        if self.market not in MARKETS:
            raise ValueError(f"market must be one of {MARKETS}, got {self.market!r}")
        if self.on_gap not in ("raise", "keep"):
            raise ValueError(f"on_gap must be 'raise' or 'keep', got {self.on_gap!r}")

        begin, finish = _span(start, end)
        series = self._fetch(code, node, begin, finish)
        if series.interval_minutes != 60:
            series = series.to_hourly()

        coverage = series.coverage()
        if coverage["missing"] and self.on_gap == "raise":
            raise MissingIntervals(
                f"{code} {node} {self.market}: {coverage['missing']} of "
                f"{coverage['expected']} intervals were never published "
                f"({coverage['coverage']:.1%} coverage). First gaps: "
                f"{series.gaps()[:3]}. Every model here fits on moments of the "
                "series, so a nan would become a nan forecast and be recorded as "
                "a score. Mask or impute deliberately, then pass on_gap='keep'."
            )
        index = series.timestamps.astype("datetime64[h]")
        return index, series.values.astype(float)

    def _fetch(self, code: str, node: str, begin: datetime, finish: datetime):
        if code == "CAISO":
            from mkt import caiso

            return caiso.load_lmp(node, begin, finish, market=self.market, cache=self.cache)
        if code == "ERCOT":
            from mkt import ercot

            load = ercot.load_dam_spp if self.market == "DAM" else ercot.load_rtm_spp
            return load(node, begin, finish, cache=self.cache)
        from mkt import grid

        return grid.load_lmp(code, node, begin, finish, market=self.market)


def _span(start: str, end: str) -> tuple[datetime, datetime]:
    """Parse the adapter's date strings into the aware datetimes ``mkt`` takes."""
    begin = np.datetime64(start, "h").astype(datetime).replace(tzinfo=UTC)
    finish = np.datetime64(end, "h").astype(datetime).replace(tzinfo=UTC)
    if finish <= begin:
        raise ValueError(f"end {end!r} is not after start {start!r}")
    return begin, finish


def load_prices(iso: str, node: str, start: str, end: str, source: PriceSource | None = None):
    """Front door for price history. Swap ``source`` for a live adapter."""
    return (source or SyntheticSource()).hourly(iso, node, start, end)
