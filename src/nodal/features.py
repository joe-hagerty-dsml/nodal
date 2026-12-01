"""Calendar and lag features shared by every model in the harness."""

from __future__ import annotations

import numpy as np


def calendar_features(index: np.ndarray) -> dict[str, np.ndarray]:
    """Hour-of-day, day-of-week, and their cyclical encodings."""
    idx = np.asarray(index)
    hours = idx.astype("datetime64[h]").astype(int) % 24
    days = (idx.astype("datetime64[D]").astype(int) + 4) % 7  # 1970-01-01 was a Thursday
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
