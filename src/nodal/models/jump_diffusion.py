"""Mean-reverting jump diffusion.

The standard structural model for electricity prices, and the reason it is
standard is that it is the simplest process that reproduces all three things a
price series does: it reverts to a level, it jumps, and **the jumps revert
too**.

That last property is what rules out the obvious alternative. A model with
heavy-tailed i.i.d. innovations can match the marginal distribution of prices
exactly and still be useless, because it produces a $3,000/MWh hour followed by
another $3,000/MWh hour with the same probability as any other. Real scarcity
decays within hours. The dynamics, not the marginals, are what a dispatch or
bidding decision consumes.

The process, on the deseasonalized residual :math:`x_t`:

.. math::

    dx_t = \\alpha(\\mu - x_t)\\,dt + \\sigma\\,dW_t + J_t\\,dN_t

with :math:`N_t` Poisson of intensity :math:`\\lambda` and jump sizes
:math:`J_t` drawn from a fitted exponential. Discretized at one hour, the
diffusion part is an AR(1), which is what makes estimation tractable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from filt import ScenarioSet

from nodal.models.seasonal import HourOfWeekProfile

__all__ = ["MeanRevertingJumpDiffusion"]


def _robust_sigma(x: np.ndarray) -> float:
    """Scale estimate that the jumps cannot inflate.

    The sample standard deviation of a series containing jumps is mostly a
    measurement of the jumps, so using it to *detect* jumps is circular. The
    median absolute deviation has a breakdown point of 50%: it is unmoved until
    half the data are contaminated.
    """
    mad = float(np.median(np.abs(x - np.median(x))))
    return mad / 0.6745 if mad > 0 else float(np.std(x)) or 1.0


@dataclass
class MeanRevertingJumpDiffusion:
    """Fit and simulate a mean-reverting jump diffusion.

    Parameters
    ----------
    jump_threshold:
        How many robust standard deviations a one-step change must exceed to
        be classified as a jump. Three is conventional; lower values absorb
        ordinary volatility into the jump component and leave the diffusion
        looking implausibly calm.
    seasonal:
        Remove an hour-of-week profile before fitting. Leave this on: fitting
        the process to raw prices measures the diurnal cycle as if it were
        mean reversion, and reports a half-life of a few hours for every
        market on earth.
    drop_reversions:
        Whether the post-jump reversion is also withheld from the AR(1) fit.
        Default ``False``, and the default changed in 0.3 after the old
        behavior was measured against two years of CAISO.

        Withholding it cost a factor of three to six on the half-life -
        29 h at NP15 where keeping the reversions gives 16 h, and 45 h at
        SP15 against 9 h - while removing only 2-7% of the transitions. The
        reason it costs so much is that the excluded moves are the largest
        reversions in the series and an AR(1) slope is driven by its
        extremes.

        The argument for keeping them is internal to this model rather than
        a matter of preference. There is no separate jump-decay process
        here: a jump enters the state and decays through the OU term. So the
        move after a jump *is* the reversion mechanism this parameter
        measures, and withholding it discards the best evidence about the
        quantity being estimated. Withholding the jump itself stays right -
        that one is not a diffusion step.

        ``True`` restores the pre-0.3 behavior, for reproducing an older run.
    """

    jump_threshold: float = 3.0
    reversion_window: int = 3
    seasonal: bool = True
    seed: int = 0
    drop_reversions: bool = False

    # fitted
    alpha: float = field(default=np.nan, init=False)
    mu: float = field(default=np.nan, init=False)
    sigma: float = field(default=np.nan, init=False)
    lam: float = field(default=np.nan, init=False)
    jump_scale: float = field(default=np.nan, init=False)
    jump_sign: float = field(default=1.0, init=False)
    _profile: HourOfWeekProfile | None = field(default=None, init=False)
    _last: float = field(default=np.nan, init=False)

    def __post_init__(self) -> None:
        if self.jump_threshold <= 0:
            raise ValueError("jump_threshold must be positive")
        if self.reversion_window < 1:
            raise ValueError("reversion_window must be at least one period")

    # ------------------------------------------------------------------
    def fit(self, y: np.ndarray, index: np.ndarray | None = None) -> MeanRevertingJumpDiffusion:
        """Estimate the parameters by separating jumps from diffusion first.

        Jumps and mean reversion are confounded: a large move is either a jump
        or a fast reversion, and no single-pass estimator can tell them apart.
        The usual resolution, used here, is to classify first on a robust
        scale, then estimate each component on the data assigned to it.
        """
        y = np.asarray(y, dtype=float).ravel()
        if y.size < 48:
            raise ValueError("estimation needs at least two days of hourly data")

        if self.seasonal:
            if index is None:
                raise ValueError("seasonal fitting needs the timestamp index")
            self._profile = HourOfWeekProfile().fit(y, index)
            x = self._profile.transform(y, index)
        else:
            self._profile = None
            x = y.copy()

        # 1. classify jumps on the robust scale of one-step changes.
        #
        # A spike produces *two* large differences: the jump up, and the
        # reversion down one step later. Counting both doubles the estimated
        # intensity and cancels the sign, so a market whose spikes are
        # overwhelmingly upward is reported as symmetric - and the simulated
        # paths then put mass on negative spikes that do not occur.
        #
        # Large moves within ``reversion_window`` periods after a jump are
        # therefore treated as reversion and excluded from the jump
        # statistics. They are *not* excluded from the diffusion fit by
        # default: see ``drop_reversions``, which used to be unconditionally
        # on and cost a factor of three to six on the fitted half-life.
        dx = np.diff(x)
        scale = _robust_sigma(dx)
        candidate = np.abs(dx) > self.jump_threshold * scale

        is_jump = np.zeros_like(candidate)
        is_reversion = np.zeros_like(candidate)
        refractory = 0
        for i in range(candidate.size):
            if refractory > 0:
                refractory -= 1
                if candidate[i]:
                    is_reversion[i] = True
                continue
            if candidate[i]:
                is_jump[i] = True
                refractory = self.reversion_window

        self.lam = float(is_jump.mean())
        jumps = dx[is_jump]
        if jumps.size:
            self.jump_scale = float(np.mean(np.abs(jumps)))
            # Price jumps are overwhelmingly upward; carrying the asymmetry
            # matters because a symmetric jump model puts mass on negative
            # spikes that do not occur and understates the upper tail.
            self.jump_sign = float(np.mean(np.sign(jumps)))
        else:
            self.jump_scale, self.jump_sign = 0.0, 1.0

        # 2. fit the OU part on the de-jumped series
        keep = ~(is_jump | is_reversion) if self.drop_reversions else ~is_jump
        x0, x1 = x[:-1][keep], x[1:][keep]
        if x0.size < 10:
            raise ValueError("too few non-jump transitions to estimate mean reversion")

        # AR(1): x_{t+1} = a + b x_t + e, with b = exp(-alpha*dt)
        b, a = np.polyfit(x0, x1, 1)
        b = float(np.clip(b, 1e-6, 0.999999))
        self.alpha = float(-np.log(b))
        self.mu = float(a / (1.0 - b))
        resid = x1 - (a + b * x0)
        self.sigma = float(np.std(resid, ddof=2))

        self._last = float(x[-1])
        return self

    # ------------------------------------------------------------------
    @property
    def half_life_hours(self) -> float:
        """Hours for a shock to decay halfway back to the level.

        Far more interpretable than ``alpha`` itself, and the number to sanity
        check against the market: single-digit hours for a spiky nodal market,
        longer for a hub.
        """
        self._check_fitted()
        return float(np.log(2.0) / self.alpha) if self.alpha > 0 else np.inf

    @property
    def jumps_per_day(self) -> float:
        self._check_fitted()
        return float(self.lam * 24.0)

    def simulate(self, horizon: int, n_paths: int, start: float | None = None) -> np.ndarray:
        """Simulate residual paths. Shape ``(n_paths, horizon)``."""
        self._check_fitted()
        if horizon < 1 or n_paths < 1:
            raise ValueError("horizon and n_paths must be positive")

        rng = np.random.default_rng(self.seed)
        x = np.full(n_paths, self._last if start is None else float(start))
        b = float(np.exp(-self.alpha))
        out = np.empty((n_paths, horizon))

        for h in range(horizon):
            shock = rng.normal(0.0, self.sigma, n_paths)
            x = self.mu + b * (x - self.mu) + shock
            if self.lam > 0 and self.jump_scale > 0:
                hit = rng.random(n_paths) < self.lam
                size = rng.exponential(self.jump_scale, n_paths)
                direction = np.where(rng.random(n_paths) < 0.5 * (1.0 + self.jump_sign), 1.0, -1.0)
                x = x + hit * size * direction
            out[:, h] = x
        return out

    def predict(self, horizon: int, index: np.ndarray, n_scenarios: int = 200) -> ScenarioSet:
        """Forward scenarios as a ``ScenarioSet``, seasonality restored."""
        paths = self.simulate(horizon, n_scenarios)
        if self._profile is not None:
            paths = np.vstack([self._profile.inverse(p, index) for p in paths])
        return ScenarioSet(
            paths,
            index,
            "USD/MWh",
            {
                "model": "mean_reverting_jump_diffusion",
                "half_life_h": self.half_life_hours,
                "jumps_per_day": self.jumps_per_day,
            },
        )

    def summary(self) -> dict[str, float]:
        self._check_fitted()
        return {
            "alpha": self.alpha,
            "half_life_hours": self.half_life_hours,
            "mu": self.mu,
            "sigma": self.sigma,
            "lambda_hourly": self.lam,
            "jumps_per_day": self.jumps_per_day,
            "jump_scale": self.jump_scale,
            "jump_sign": self.jump_sign,
            "upward_share": 0.5 * (1.0 + self.jump_sign),
        }

    def _check_fitted(self) -> None:
        if not np.isfinite(self.alpha):
            raise RuntimeError("call fit() first")
