"""Baselines worth beating.

A benchmark suite is only honest if the trivial models are implemented as
carefully as the sophisticated ones.
"""

from __future__ import annotations

import numpy as np
from filt import ScenarioSet


class SeasonalNaive:
    """Tomorrow looks like the same hour one period ago (default: one week)."""

    def __init__(self, season: int = 168) -> None:
        if season <= 0:
            raise ValueError("season must be positive")
        self.season = season
        self._history: np.ndarray | None = None

    def fit(self, y: np.ndarray) -> SeasonalNaive:
        y = np.asarray(y, dtype=float)
        if len(y) < self.season:
            raise ValueError(f"need at least {self.season} observations")
        self._history = y
        return self

    def predict(self, horizon: int, index: np.ndarray, n_scenarios: int = 1) -> ScenarioSet:
        if self._history is None:
            raise RuntimeError("call fit() first")
        base = self._history[-self.season :]
        reps = int(np.ceil(horizon / self.season))
        path = np.tile(base, reps)[:horizon]
        if n_scenarios == 1:
            return ScenarioSet.from_path(path, index, "USD/MWh", model="seasonal_naive")
        if len(self._history) > self.season:
            resid = np.diff(self._history[-self.season * 2 :])
        else:
            resid = np.array([0.0])
        rng = np.random.default_rng(0)
        draws = path[None, :] + rng.choice(resid, size=(n_scenarios, horizon))
        return ScenarioSet(draws, index, "USD/MWh", {"model": "seasonal_naive_bootstrap"})
