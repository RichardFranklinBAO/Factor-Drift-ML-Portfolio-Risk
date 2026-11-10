"""Frozen-as-of FF25 risk feature definitions for v2 FEATURE (NO trained models).

Only past-return arrays may be passed here. Full FF25 observations within a
calendar month are highly cross-dependent; 25 repetitions of a shared diagnostic
are NOT independent factor instability observations.
"""
from __future__ import annotations

import numpy as np
from src.diagnostics.subspace import DriftConfig, diagnostic_at

A_FEATURE_COLUMNS = (
    "own_sq_mean_20", "own_sq_mean_60", "own_sq_mean_250",
    "own_ewma_sq_hl40", "own_downside_sq_mean_60",
    "own_prev_month_simple_return", "market_ew_sq_mean_20",
    "market_ew_sq_mean_60", "size_bucket", "bm_bucket",
)
B_ADDITIONAL_COLUMNS = ("pca_projector_distance", "pca_short_eigengap_ratio")
B_FEATURE_COLUMNS = A_FEATURE_COLUMNS + B_ADDITIONAL_COLUMNS

SHORT_DAYS = 250
LONG_DAYS = 1500
K_FACTORS = 5
EWMA_HALF_LIFE = 40.0
EXPECTED_ASSETS = 25


def past_only_features(
    past_returns: np.ndarray, previous_month_returns: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Construct A per-portfolio and B two market-shared predictors.

    `past_returns` includes observations through the prior trading-month close;
    it MUST NOT contain any target-month returns. The caller owns date checks.
    Inputs are daily decimal simple returns, columns in exact official FF25 order.
    """
    p = np.asarray(past_returns, dtype=np.float64)
    prev = np.asarray(previous_month_returns, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != EXPECTED_ASSETS or len(p) < LONG_DAYS:
        raise ValueError("At least 1,500 past daily FF25 return vectors required")
    if prev.ndim != 2 or prev.shape[1] != EXPECTED_ASSETS or len(prev) < 1:
        raise ValueError("Complete previous calendar month's daily FF25 returns required")
    if not np.isfinite(p).all() or not np.isfinite(prev).all():
        raise ValueError("Nonfinite inputs cannot be silently imputed")
    if (p < -1).any() or (prev < -1).any():
        raise ValueError("Simple daily returns below -100% are invalid")

    squared = p * p
    ew = p.mean(axis=1)
    ew_sq = ew * ew
    downside = np.minimum(p[-60:], 0.0) ** 2
    # We use 250 previous trading days and a 40-day half-life; normalize to one.
    weights = np.exp2(-np.arange(SHORT_DAYS - 1, -1, -1) / EWMA_HALF_LIFE)
    weights /= weights.sum()
    a = {
        "own_sq_mean_20": squared[-20:].mean(axis=0),
        "own_sq_mean_60": squared[-60:].mean(axis=0),
        "own_sq_mean_250": squared[-250:].mean(axis=0),
        "own_ewma_sq_hl40": weights @ squared[-250:],
        "own_downside_sq_mean_60": downside.mean(axis=0),
        "own_prev_month_simple_return": np.prod(1.0 + prev, axis=0) - 1.0,
        "market_ew_sq_mean_20": np.repeat(ew_sq[-20:].mean(), EXPECTED_ASSETS),
        "market_ew_sq_mean_60": np.repeat(ew_sq[-60:].mean(), EXPECTED_ASSETS),
        "size_bucket": np.repeat(np.arange(1, 6), 5),
        "bm_bucket": np.tile(np.arange(1, 6), 5),
    }
    # Call ORIGINAL frozen estimator and definition without modifying it.
    diag = diagnostic_at(p[-LONG_DAYS:], DriftConfig(short_window=SHORT_DAYS,
                                                       long_window=LONG_DAYS, k=K_FACTORS))
    b = {
        "pca_projector_distance": float(diag["projector_distance"]),
        "pca_short_eigengap_ratio": float(diag["short_eigengap_ratio"]),
    }
    if not np.isfinite(np.array(list(b.values()))).all():
        raise ValueError("Nonfinite diagnostic")
    return a, b
