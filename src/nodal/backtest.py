"""Leakage-safe evaluation.

The most common way price-forecasting results are wrong is a split that lets
the model see the future. This module exists so that cannot happen quietly.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np


def fit_model(model: Any, y: np.ndarray, index: np.ndarray) -> Any:
    """Fit a model, passing the index only to models that accept one.

    Decided by inspecting the signature rather than by calling
    ``fit(y, index)`` and retrying on ``TypeError``. The retry looks harmless
    and is not: a ``TypeError`` raised *inside* a two-argument ``fit`` - a
    ``None`` where an array was expected, say - is indistinguishable from a
    signature mismatch, so the model is silently refitted without its index
    and the harness reports a score for a model nobody asked for.
    """
    try:
        takes_index = len(inspect.signature(model.fit).parameters) >= 2
    except (TypeError, ValueError):  # pragma: no cover - C-implemented fit
        takes_index = False
    return model.fit(y, index) if takes_index else model.fit(y)


@dataclass(frozen=True)
class Fold:
    train: slice
    test: slice


@dataclass
class RollingOrigin:
    """Expanding-window splits with an optional embargo between train and test.

    Parameters
    ----------
    horizon:
        Periods forecast per fold (24 for day-ahead hourly).
    initial:
        Minimum training length before the first fold.
    step:
        Advance between folds; defaults to ``horizon`` (non-overlapping).
    embargo:
        Periods discarded between train and test to blunt leakage through
        slow-moving features.
    """

    horizon: int
    initial: int
    step: int | None = None
    embargo: int = 0

    def split(self, n: int) -> Iterator[Fold]:
        if self.horizon <= 0 or self.initial <= 0:
            raise ValueError("horizon and initial must be positive")
        step = self.step or self.horizon
        start = self.initial
        while start + self.embargo + self.horizon <= n:
            test_start = start + self.embargo
            yield Fold(slice(0, start), slice(test_start, test_start + self.horizon))
            start += step

    def n_folds(self, n: int) -> int:
        return sum(1 for _ in self.split(n))


def _score_fold(job) -> tuple[float, float, float]:
    """Fit and score one fold. Module-level so a process pool can pickle it."""
    from filt.scoring import crps_ensemble, pinball_loss

    y, index, fold, model, horizon, kw = job
    # Index-aware models (anything deseasonalizing on hour-of-week) cannot be
    # fitted without it, so route through the same resolver the leaderboard
    # uses rather than assuming a one-argument fit.
    fit_model(model, y[fold.train], index[fold.train])
    fc = model.predict(horizon, index[fold.test], **kw)
    truth = y[fold.test]
    return (
        crps_ensemble(truth, fc.values),
        pinball_loss(truth, fc.quantile(0.1), 0.1),
        pinball_loss(truth, fc.quantile(0.9), 0.9),
    )


def evaluate(
    y: np.ndarray, model, splitter: RollingOrigin, index: np.ndarray, n_jobs: int = 1, **kw
) -> dict:
    """Run a model through every fold and return CRPS / pinball summaries.

    Folds are independent once the splits are fixed, so ``n_jobs`` spreads
    them across processes via :func:`filt.parallel.map_solves`. The default
    stays serial: for cheap models the pool costs more than it saves, and the
    gain only appears when fitting dominates.
    """
    from copy import deepcopy

    from filt.parallel import map_solves

    y = np.asarray(y, dtype=float)
    jobs = [
        (y, index, fold, deepcopy(model), splitter.horizon, kw) for fold in splitter.split(len(y))
    ]
    scored = map_solves(_score_fold, jobs, n_jobs=n_jobs)
    crps = [s[0] for s in scored]
    p10 = [s[1] for s in scored]
    p90 = [s[2] for s in scored]
    if not crps:
        raise ValueError("no folds produced - check initial/horizon against series length")
    return {
        "n_folds": len(crps),
        "crps": float(np.mean(crps)),
        "pinball_10": float(np.mean(p10)),
        "pinball_90": float(np.mean(p90)),
    }
