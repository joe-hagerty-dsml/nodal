"""Calendar and lag features shared by every model in the harness."""

from __future__ import annotations

import numpy as np


def calendar_features(index: np.ndarray) -> dict[str, np.ndarray]:
    """Hour-of-day, day-of-week, and their cyclical encodings.

    ``dow`` is **Monday = 0 ... Sunday = 6**, matching
    :meth:`datetime.date.weekday`, so ``is_weekend`` is Saturday and Sunday.

    >>> idx = np.array(["2024-01-01T00", "2024-01-06T00", "2024-01-07T00"], dtype="datetime64[h]")
    >>> f = calendar_features(idx)          # Monday, Saturday, Sunday
    >>> f["dow"].tolist(), f["is_weekend"].tolist()
    ([0, 5, 6], [0.0, 1.0, 1.0])
    """
    idx = np.asarray(index)
    hours = idx.astype("datetime64[h]").astype(int) % 24
    # 1970-01-01 was a Thursday, which is weekday 3 under Monday = 0, so the
    # epoch day has to be shifted by 3 and not by 4. The off-by-one is easy to
    # carry because it still produces a clean 0..6 cycle - it just starts it on
    # Sunday, which silently makes `is_weekend` mean Friday and Saturday.
    days = (idx.astype("datetime64[D]").astype(int) + 3) % 7
    return {
        "hour": hours,
        "dow": days,
        "hour_sin": np.sin(2 * np.pi * hours / 24),
        "hour_cos": np.cos(2 * np.pi * hours / 24),
        "is_weekend": (days >= 5).astype(float),
    }


def lagged(x: np.ndarray, lags: list[int]) -> np.ndarray:
    """Matrix of lagged columns; rows before the longest lag are NaN."""
    x = np.asarray(x, dtype=float)
    out = np.full((len(x), len(lags)), np.nan)
    for j, lag in enumerate(lags):
        if lag <= 0:
            raise ValueError("lags must be positive - no peeking at the future")
        out[lag:, j] = x[:-lag]
    return out
