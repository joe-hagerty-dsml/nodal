"""Leakage-safe evaluation.

The most common way price-forecasting results are wrong is a split that lets
the model see the future. This module exists so that cannot happen quietly.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np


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


def evaluate(y: np.ndarray, model, splitter: RollingOrigin, index: np.ndarray, **kw) -> dict:
    """Run a model through every fold and return CRPS / pinball summaries."""
    from filt.scoring import crps_ensemble, pinball_loss

    y = np.asarray(y, dtype=float)
    crps, p10, p90 = [], [], []
    for fold in splitter.split(len(y)):
        model.fit(y[fold.train])
        fc = model.predict(splitter.horizon, index[fold.test], **kw)
        truth = y[fold.test]
        crps.append(crps_ensemble(truth, fc.values))
        p10.append(pinball_loss(truth, fc.quantile(0.1), 0.1))
        p90.append(pinball_loss(truth, fc.quantile(0.9), 0.9))
    if not crps:
        raise ValueError("no folds produced - check initial/horizon against series length")
    return {
        "n_folds": len(crps),
        "crps": float(np.mean(crps)),
        "pinball_10": float(np.mean(p10)),
        "pinball_90": float(np.mean(p90)),
    }
