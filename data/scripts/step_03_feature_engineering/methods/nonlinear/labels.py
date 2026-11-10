"""FF25 next-calendar-month observed mean daily squared simple returns."""
from __future__ import annotations
import numpy as np


def next_month_second_moment(target_month_decimal_returns: np.ndarray) -> np.ndarray:
    r = np.asarray(target_month_decimal_returns, dtype=np.float64)
    if r.ndim != 2 or r.shape[1] != 25 or len(r) < 1 or not np.isfinite(r).all():
        raise ValueError("Requires nonempty, finite target-month 25-portfolio daily panel")
    if (r < -1).any():
        raise ValueError("Invalid decimal simple return below -100%")
    out = np.mean(r ** 2, axis=0)
    if not (np.isfinite(out).all() and (out > 0).all()):
        raise ValueError("Target second moments must be strictly positive; no silent floor for labels")
    return out
