"""Plain and Ledoit-Wolf short-window covariance baselines (decimals squared)."""
from __future__ import annotations
import numpy as np
from sklearn.covariance import LedoitWolf


def make_spd(matrix: np.ndarray, floor_rel: float = 1e-8) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Covariance must be square")
    if not np.isfinite(matrix).all():
        raise ValueError("Covariance matrix has nonfinite entries")
    sym = 0.5 * (matrix + matrix.T)
    eigenvalues, vectors = np.linalg.eigh(sym)
    floor = max(float(np.trace(sym) / len(sym)) * floor_rel, 1e-14)
    return (vectors * np.maximum(eigenvalues, floor)) @ vectors.T


def sample_cov(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or len(x) < 3 or not np.isfinite(x).all():
        raise ValueError("Sample data must be finite T x N, with T >= 3")
    return make_spd(np.cov(x, rowvar=False, ddof=1))


def ledoit_wolf_cov(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or len(x) < 3 or not np.isfinite(x).all():
        raise ValueError("LW data must be finite T x N, with T >= 3")
    return make_spd(LedoitWolf(assume_centered=False).fit(x).covariance_)
