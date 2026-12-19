"""Seasonal profiles.

Electricity prices carry a strong, stable hour-of-week shape: the same hour on
the same weekday looks similar across months in a way that the level does not.
Every stochastic model in this package therefore works on the *residual* after
that shape is removed, for two reasons.

First, mean reversion is only meaningful relative to something. An
Ornstein-Uhlenbeck model fitted to raw prices infers a reversion speed that is
mostly the diurnal cycle pulling the series back and forth, which is not
reversion at all and gives a half-life of a few hours regardless of the market.

Second, a regime model fitted to raw prices will find "night" and "day" as its
two states, because that is the largest variance in the series. The regimes
worth finding - adequate and scarce - are far smaller in variance and are
invisible until the cycle is taken out.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HOURS_PER_WEEK = 168


def hour_of_week(index: np.ndarray) -> np.ndarray:
    """Hour-of-week index in ``[0, 168)``, Monday 00:00 UTC being zero.

    >>> idx = np.array(["2024-01-01T00", "2024-01-01T13", "2024-01-07T23"],
    ...                dtype="datetime64[h]")
    >>> list(hour_of_week(idx))             # Monday 00:00, Monday 13:00, Sunday 23:00
    [0, 13, 167]
    """
    idx = np.asarray(index)
    hours = idx.astype("datetime64[h]").astype(np.int64)
    # 1970-01-01 was a Thursday - weekday 3 under Monday = 0 - so the epoch
    # hour sits 72 hours into its week and that is the shift that puts Monday
    # 00:00 at zero. Shifting by 96 also yields a clean 0..167 cycle, which is
    # why it survives a round trip through transform/inverse untouched; it just
    # labels every bucket a day late, so the profile plots as Sunday-first.
    return ((hours + 72) % HOURS_PER_WEEK).astype(int)


@dataclass
class HourOfWeekProfile:
    """Additive hour-of-week profile, estimated robustly.

    The profile uses the **median** rather than the mean of each hour-of-week
    bucket. A handful of scarcity hours in a three-month sample would drag the
    mean of that bucket upward by tens of dollars, and the model would then
    treat every subsequent occurrence of that hour as expensive - permanently
    encoding one storm into the seasonal shape.
    """

    profile: np.ndarray | None = None
    level: float = 0.0

    def fit(self, y: np.ndarray, index: np.ndarray) -> HourOfWeekProfile:
        y = np.asarray(y, dtype=float)
        how = hour_of_week(index)
        if y.size != how.size:
            raise ValueError("values and index must align")

        self.level = float(np.median(y))
        profile = np.zeros(HOURS_PER_WEEK)
        for h in range(HOURS_PER_WEEK):
            bucket = y[how == h]
            # An unobserved hour-of-week keeps the overall level rather than a
            # zero, which would otherwise punch a hole in the profile.
            profile[h] = float(np.median(bucket)) - self.level if bucket.size else 0.0
        self.profile = profile
        return self

    def transform(self, y: np.ndarray, index: np.ndarray) -> np.ndarray:
        """Remove the seasonal shape, returning the residual."""
        self._check_fitted()
        return np.asarray(y, dtype=float) - self.level - self.profile[hour_of_week(index)]

    def inverse(self, residual: np.ndarray, index: np.ndarray) -> np.ndarray:
        """Add the seasonal shape back."""
        self._check_fitted()
        return np.asarray(residual, dtype=float) + self.level + self.profile[hour_of_week(index)]

    def expected(self, index: np.ndarray) -> np.ndarray:
        """The seasonal expectation alone, with no residual."""
        self._check_fitted()
        return self.level + self.profile[hour_of_week(index)]

    def _check_fitted(self) -> None:
        if self.profile is None:
            raise RuntimeError("call fit() before using the profile")
