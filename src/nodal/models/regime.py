"""Regime-switching price model.

Built on :mod:`filt.markov`. The model is a two-state Gaussian hidden Markov
model on the deseasonalized residual, with an AR(1) within each state, so the
two regimes differ in level, volatility *and* persistence.

Why that matters: scarcity is not merely "higher prices". It is higher prices
with different dynamics - volatility several times larger and reversion much
faster, because the condition causing it (a unit trip, a demand peak) resolves.
A model that only shifts the mean between regimes reproduces the level and
misses the behavior.

The regime path is sampled forward from the transition matrix rather than
fixed, so the ensemble spreads for the right reason: some paths enter scarcity
and some do not, and the width of the forecast distribution at a given hour is
the probability of that branch rather than an assumed variance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from filt import ScenarioSet
from filt.markov import MarkovSwitching, fit_two_state

from nodal.models.seasonal import HourOfWeekProfile

__all__ = ["RegimeSwitchingAR"]


@dataclass
class RegimeSwitchingAR:
    """Two-state regime-switching AR(1) on the deseasonalized residual.

    Parameters
    ----------
    seasonal:
        Remove an hour-of-week profile first. This is close to mandatory: on
        raw prices the two states the EM finds are "night" and "day", because
        that is the largest variance in the series, and the scarcity regime -
        which is what the model exists to find - stays hidden inside both.
    """

    seasonal: bool = True
    seed: int = 0
    max_iter: int = 200

    model: MarkovSwitching | None = field(default=None, init=False)
    ar: np.ndarray | None = field(default=None, init=False)
    resid_sd: np.ndarray | None = field(default=None, init=False)
    converged: bool = field(default=False, init=False)
    _profile: HourOfWeekProfile | None = field(default=None, init=False)
    _state_prob: np.ndarray | None = field(default=None, init=False)
    _last: float = field(default=np.nan, init=False)

    def fit(self, y: np.ndarray, index: np.ndarray | None = None) -> RegimeSwitchingAR:
        y = np.asarray(y, dtype=float).ravel()
        if y.size < 168:
            raise ValueError("identifying two regimes needs at least a week of data")

        if self.seasonal:
            if index is None:
                raise ValueError("seasonal fitting needs the timestamp index")
            self._profile = HourOfWeekProfile().fit(y, index)
            x = self._profile.transform(y, index)
        else:
            self._profile = None
            x = y.copy()

        fit = fit_two_state(x, max_iter=self.max_iter, seed=self.seed)
        self.model = fit["model"]
        self.converged = bool(fit["converged"])

        # Within-regime AR(1), weighted by the smoothed probability that each
        # transition belonged to that state. Weighting rather than hard
        # assignment keeps the uncertain periods from being forced into one
        # regime and biasing both.
        gamma = np.asarray(self.model.smooth(x)["smoothed"])
        k = self.model.n_states
        self.ar = np.zeros(k)
        self.resid_sd = np.zeros(k)
        x0, x1 = x[:-1], x[1:]
        for s in range(k):
            w = gamma[1:, s]
            if w.sum() < 10:  # pragma: no cover - degenerate regime
                self.ar[s], self.resid_sd[s] = 0.0, float(self.model.sigma[s])
                continue
            c0 = x0 - self.model.mu[s]
            c1 = x1 - self.model.mu[s]
            denom = float((w * c0 * c0).sum())
            phi = float((w * c0 * c1).sum() / denom) if denom > 0 else 0.0
            self.ar[s] = float(np.clip(phi, -0.99, 0.99))
            resid = c1 - self.ar[s] * c0
            self.resid_sd[s] = float(np.sqrt(max((w * resid**2).sum() / w.sum(), 1e-12)))

        self._state_prob = np.asarray(self.model.filter(x)["filtered"])[-1]
        self._last = float(x[-1])
        return self

    def simulate(self, horizon: int, n_paths: int) -> tuple[np.ndarray, np.ndarray]:
        """Simulate residual paths and their regime paths."""
        self._check_fitted()
        rng = np.random.default_rng(self.seed)
        k = self.model.n_states

        state = rng.choice(k, size=n_paths, p=self._state_prob)
        x = np.full(n_paths, self._last)
        paths = np.empty((n_paths, horizon))
        states = np.empty((n_paths, horizon), dtype=int)

        for h in range(horizon):
            draw = rng.random(n_paths)
            cum = np.cumsum(self.model.transition[state], axis=1)
            state = (draw[:, None] > cum).sum(axis=1).clip(0, k - 1)

            mu = self.model.mu[state]
            phi = self.ar[state]
            sd = self.resid_sd[state]
            x = mu + phi * (x - mu) + rng.normal(0.0, 1.0, n_paths) * sd
            paths[:, h] = x
            states[:, h] = state
        return paths, states

    def predict(self, horizon: int, index: np.ndarray, n_scenarios: int = 200) -> ScenarioSet:
        paths, states = self.simulate(horizon, n_scenarios)
        if self._profile is not None:
            paths = np.vstack([self._profile.inverse(p, index) for p in paths])
        # The scarce regime is the highest-mean state, which fit_two_state
        # orders last. Keying off ``states.max()`` instead looks equivalent
        # and inverts exactly when it matters: if no path ever leaves the
        # calm regime the max is 0, and a forecast with no scarcity at all
        # reports a scarce share of 100%.
        scarce = self.model.n_states - 1
        return ScenarioSet(
            paths,
            index,
            "USD/MWh",
            {
                "model": "regime_switching_ar",
                "scarce_share": float((states == scarce).mean()),
                "converged": self.converged,
            },
        )

    def regime_probability(self, y: np.ndarray, index: np.ndarray | None = None) -> np.ndarray:
        """Filtered probability of the high regime, period by period.

        Filtered, not smoothed: this conditions only on the past, so it can be
        produced in real time and used in a backtest without leaking.
        """
        self._check_fitted()
        y = np.asarray(y, dtype=float).ravel()
        if self._profile is not None:
            if index is None:
                raise ValueError(
                    "this model was fitted with a seasonal profile, so scoring new data "
                    "needs its timestamp index"
                )
            x = self._profile.transform(y, index)
        else:
            x = y
        return np.asarray(self.model.filter(x)["filtered"])[:, -1]

    def summary(self) -> dict[str, object]:
        self._check_fitted()
        return {
            "mu": self.model.mu.tolist(),
            "sigma": self.model.sigma.tolist(),
            "ar": self.ar.tolist(),
            "resid_sd": self.resid_sd.tolist(),
            "expected_duration_h": self.model.expected_duration().tolist(),
            "stationary": self.model.stationary().tolist(),
            "converged": self.converged,
        }

    def _check_fitted(self) -> None:
        if self.model is None:
            raise RuntimeError("call fit() first")
