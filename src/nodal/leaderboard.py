"""The leaderboard.

A benchmark harness is only useful if running it is easier than not running it.
This module takes a dict of named models, scores them all through the same
splitter on the same data, and returns a ranked table - so a claim like
"regime switching beats seasonal naive in scarcity hours" is one function call
away from being checked rather than asserted.

Two design choices are load-bearing. Ranking is by CRPS, because it is proper
and because point error is indifferent to the spread that a dispatch decision
consumes. And every model is scored on *identical* folds from one splitter
instance, because the most common reason two published results disagree is
that they were not computed on the same splits.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from filt.parallel import map_solves
from filt.scoring import crps_ensemble, pinball_loss

from nodal.backtest import RollingOrigin

__all__ = ["Leaderboard", "Entry", "run_leaderboard"]


@dataclass
class Entry:
    """One model's results."""

    name: str
    crps: float
    pinball_10: float
    pinball_90: float
    mae: float
    coverage_80: float
    n_folds: int
    failed: str | None = None

    @property
    def ok(self) -> bool:
        return self.failed is None


@dataclass
class Leaderboard:
    """Ranked results, with a reference model for skill scores."""

    entries: list[Entry] = field(default_factory=list)
    reference: str | None = None

    def ranked(self) -> list[Entry]:
        """Successful entries, best CRPS first. Failures sort to the end."""
        good = [e for e in self.entries if e.ok]
        bad = [e for e in self.entries if not e.ok]
        return sorted(good, key=lambda e: e.crps) + bad

    def skill(self, entry: Entry) -> float | None:
        """CRPS skill score against the reference, positive meaning better."""
        if self.reference is None:
            return None
        base = next((e for e in self.entries if e.name == self.reference and e.ok), None)
        if base is None or base.crps <= 0 or not entry.ok:
            return None
        return 1.0 - entry.crps / base.crps

    def table(self) -> str:
        """A plain-text table, because a leaderboard that needs a plotting
        library to read is a leaderboard nobody checks."""
        rows = self.ranked()
        width = max((len(e.name) for e in rows), default=10) + 2
        head = (
            f"{'model':<{width}}{'CRPS':>9}{'skill':>8}{'p10':>8}{'p90':>8}{'MAE':>9}{'cov80':>8}"
        )
        lines = [head, "-" * len(head)]
        for e in rows:
            if not e.ok:
                lines.append(f"{e.name:<{width}}{'failed: ' + e.failed[:40]:>42}")
                continue
            sk = self.skill(e)
            sk_text = (
                "ref" if e.name == self.reference else (f"{sk:+.1%}" if sk is not None else "-")
            )
            lines.append(
                f"{e.name:<{width}}{e.crps:>9.3f}{sk_text:>8}{e.pinball_10:>8.3f}"
                f"{e.pinball_90:>8.3f}{e.mae:>9.3f}{e.coverage_80:>7.1%}"
            )
        return "\n".join(lines)


def _score_model(job: tuple) -> Entry:
    """Fit and score one model across every fold. Module-level so it pickles."""
    name, model, y, index, splitter, n_scenarios = job
    crps, p10, p90, mae, cover = [], [], [], [], []
    try:
        for fold in splitter.split(len(y)):
            fitted = deepcopy(model)
            try:
                fitted.fit(y[fold.train], index[fold.train])
            except TypeError:
                fitted.fit(y[fold.train])
            fc = fitted.predict(splitter.horizon, index[fold.test], n_scenarios=n_scenarios)
            truth = y[fold.test]
            crps.append(crps_ensemble(truth, fc.values))
            p10.append(pinball_loss(truth, fc.quantile(0.1), 0.1))
            p90.append(pinball_loss(truth, fc.quantile(0.9), 0.9))
            mae.append(float(np.abs(fc.mean() - truth).mean()))
            lo, hi = fc.quantile([0.1, 0.9])
            cover.append(float(np.mean((truth >= lo) & (truth <= hi))))
    except Exception as exc:  # noqa: BLE001 - a failing model must not stop the board
        return Entry(
            name, np.nan, np.nan, np.nan, np.nan, np.nan, 0, failed=f"{type(exc).__name__}: {exc}"
        )

    if not crps:
        return Entry(name, np.nan, np.nan, np.nan, np.nan, np.nan, 0, failed="no folds produced")
    return Entry(
        name=name,
        crps=float(np.mean(crps)),
        pinball_10=float(np.mean(p10)),
        pinball_90=float(np.mean(p90)),
        mae=float(np.mean(mae)),
        coverage_80=float(np.mean(cover)),
        n_folds=len(crps),
    )


def run_leaderboard(
    y: np.ndarray,
    index: np.ndarray,
    models: dict[str, Any],
    splitter: RollingOrigin | None = None,
    *,
    n_scenarios: int = 200,
    reference: str | None = None,
    n_jobs: int = 1,
) -> Leaderboard:
    """Score every model on identical folds and rank them.

    A model that raises is recorded as a failure rather than taking the run
    down with it - a leaderboard whose whole run is lost because one
    experimental model crashed is a leaderboard that stops being run.

    ``reference`` names the model that skill scores are computed against.
    Seasonal-naive is the honest choice for price work: it is free, it is
    surprisingly hard to beat on calm days, and a model that cannot beat it
    has not earned its complexity.
    """
    y = np.asarray(y, dtype=float)
    if not models:
        raise ValueError("nothing to rank")
    splitter = splitter or RollingOrigin(horizon=24, initial=336)
    if reference is not None and reference not in models:
        raise KeyError(f"reference {reference!r} is not among the models")

    jobs = [(name, model, y, index, splitter, n_scenarios) for name, model in models.items()]
    entries = map_solves(_score_model, jobs, n_jobs=n_jobs)
    return Leaderboard(entries=list(entries), reference=reference)


def nominal_coverage_gap(board: Leaderboard, nominal: float = 0.8) -> dict[str, float]:
    """How far each model's 80% interval is from actually covering 80%.

    Reported separately from the ranking because it is a calibration
    diagnostic, not a score: an interval can be perfectly calibrated and
    useless if it is wide enough to contain everything.
    """
    return {e.name: e.coverage_80 - nominal for e in board.entries if e.ok}
