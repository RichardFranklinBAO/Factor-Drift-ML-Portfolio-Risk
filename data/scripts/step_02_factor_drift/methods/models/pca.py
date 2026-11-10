"""Conventional fixed-window PCA factor covariance with diagonal residuals.

No PCA-factor interpretation is imposed. Not an exact reproduction of either
2026 paper; this is deliberately the simple Stage-1 benchmark.
"""
from __future__ import annotations
import numpy as np
from src.models.cov_baselines import make_spd


def pca_factor_cov(x: np.ndarray, n_factors: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all() or x.shape[0] < 3:
        raise ValueError("PCA data must be finite T x N with T >= 3")
    if not 1 <= n_factors < min(x.shape):
        raise ValueError("Need 1 <= k < min(T, N)")
    # Ordinary sample covariance diagonalized by PCA; all centering uses past only.
    centered = x - x.mean(axis=0)
    s = (centered.T @ centered) / (len(x) - 1)
    eigval, eigvec = np.linalg.eigh(s)
    inds = np.argsort(eigval)[-n_factors:]
    eigval, eigvec = eigval[inds], eigvec[:, inds]
    factor_cov = (eigvec * np.maximum(eigval, 0.0)) @ eigvec.T
    # Residual variance from the same history, diagonal by specification.
    # This recovers the sample diagonal unless a numerical floor is required.
    resid = np.diag(s) - np.diag(factor_cov)
    floor = max(np.trace(s) / len(s) * 1e-6, 1e-14)
    resid = np.maximum(resid, floor)
    return make_spd(factor_cov + np.diag(resid))
