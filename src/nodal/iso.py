"""ISO adapters.

Each ISO exposes prices differently; the adapter boundary keeps that mess out
of the models. Live adapters (ERCOT, CAISO, MISO, PJM, SPP) wrap ``gridstatus``
in v0.2 - the synthetic source exists so tests never touch the network.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

ISOS = ("ERCOT", "CAISO", "MISO", "PJM", "SPP")


class PriceSource(Protocol):
    """Anything that can hand back an hourly price history."""

    def hourly(self, iso: str, node: str, start: str, end: str) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(timestamps, prices)`` in USD/MWh."""
        ...


@dataclass
class SyntheticSource:
    """Reproducible stand-in with the features that matter: daily shape,
    weekly seasonality, mean reversion, and rare upward spikes."""

    seed: int = 0
    spike_rate: float = 0.004
    spike_size: float = 900.0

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
        noise = np.zeros(n)
        for i in range(1, n):  # Ornstein-Uhlenbeck style mean reversion
            noise[i] = 0.85 * noise[i - 1] + rng.normal(0, 3.0)
        spikes = (rng.random(n) < self.spike_rate) * rng.exponential(self.spike_size, n)
        prices = level + daily + weekly + noise + spikes
        index = begin + t * np.timedelta64(1, "h")
        return index, prices


def load_prices(iso: str, node: str, start: str, end: str, source: PriceSource | None = None):
    """Front door for price history. Swap ``source`` for a live adapter."""
    return (source or SyntheticSource()).hourly(iso, node, start, end)
