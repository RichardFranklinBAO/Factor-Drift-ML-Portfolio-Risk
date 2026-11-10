"""Stage 2: rotation/sign-invariant factor-subspace diagnostics (past-only).

The projector measures subspace geometry, not identified economic loadings.
Rolling distance may also respond to changes in factor variances or noise.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DriftConfig:
    short_window: int = 250
    long_window: int = 1500
    k: int = 5
    recent_vol_window: int = 60
    validation_start: str = "2012-01-01"
    validation_end: str = "2017-12-31"
    test_start: str = "2018-01-01"
    test_end: str = "2025-12-31"
    threshold_quantile: float = 0.95


def pca_loadings(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return orthonormal top-k eigenvectors, eigenvalues descending.

    Uses n-1 sample covariance with sample-mean centering, as in Stage 1.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("finite T-by-N returns required")
    t, n = x.shape
    if not (t >= 3 and 1 <= k < min(t, n)):
        raise ValueError("invalid window or factor number")
    s = np.cov(x, rowvar=False, ddof=1)
    vals, vecs = np.linalg.eigh(s)
    order = np.argsort(vals)[::-1]
    return vecs[:, order[:k]], vals[order]


def projector(u: np.ndarray) -> np.ndarray:
    """Orthogonal projector: invariant to any k-by-k orthogonal rotation."""
    u = np.asarray(u, dtype=float)
    if u.ndim != 2 or not np.allclose(u.T @ u, np.eye(u.shape[1]), atol=1e-8):
        raise ValueError("basis must have orthonormal columns")
    return u @ u.T


def projector_distance(u: np.ndarray, v: np.ndarray) -> float:
    """Frobenius distance of projectors, in [0, sqrt(2k)]."""
    if u.shape != v.shape:
        raise ValueError("subspaces must share ambient dimension and rank")
    # numerically efficient identity; equal to ||U U' - V V'||_F
    k = u.shape[1]
    d2 = 2.0 * k - 2.0 * float(np.linalg.norm(u.T @ v, ord="fro") ** 2)
    return float(np.sqrt(max(0.0, d2)))


def eigengap_ratio(eigenvalues: np.ndarray, k: int) -> float:
    """Scale-free top-k boundary eigengap: (lambda_k-lambda_(k+1))/lambda_1."""
    vals = np.asarray(eigenvalues, dtype=float)
    if k < 1 or len(vals) <= k or not np.isfinite(vals).all() or vals[0] <= 0:
        raise ValueError("eigenvalues invalid")
    return float((vals[k - 1] - vals[k]) / vals[0])


def diagnostic_at(x: np.ndarray, config: DriftConfig) -> dict[str, float]:
    """x contains ONLY available returns as of a given decision date."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 2 or len(arr) < config.long_window:
        raise ValueError("requires all past long-window returns")
    if config.k >= arr.shape[1]:
        raise ValueError("k must be less than number of assets")
    us, vs = pca_loadings(arr[-config.short_window:], config.k)
    ul, vl = pca_loadings(arr[-config.long_window:], config.k)
    dist = projector_distance(us, ul)
    recent_ew = arr[-config.recent_vol_window:].mean(axis=1)
    recent_vol_ann = float(np.std(recent_ew, ddof=1) * np.sqrt(252))
    return {
        "projector_distance": dist,
        "normalized_distance": dist / np.sqrt(2 * config.k),
        "short_eigengap_ratio": eigengap_ratio(vs, config.k),
        "long_eigengap_ratio": eigengap_ratio(vl, config.k),
        "recent_ew_vol_annualized": recent_vol_ann,
    }


def monthly_diagnostics(returns: pd.DataFrame, cfg: DriftConfig) -> pd.DataFrame:
    """For month m, diagnostic uses ONLY data through prior trading month end."""
    if not returns.index.is_unique or not returns.index.is_monotonic_increasing:
        raise ValueError("trading index must be unique/sorted")
    if returns.isna().any().any() or not np.isfinite(returns.to_numpy()).all():
        raise ValueError("missing or infinite returns")
    records = []
    for period, block in returns.groupby(returns.index.to_period("M"), sort=True):
        first = block.index[0]
        past = returns.loc[returns.index < first]
        if len(past) < cfg.long_window:
            continue
        asof = past.index[-1]
        metrics = diagnostic_at(past.iloc[-cfg.long_window:].to_numpy(), cfg)
        records.append({"period": str(period), "as_of": str(asof.date()),
                        "first_future": str(first.date()), "year": period.year,
                        "k": cfg.k, "n_past": int(len(past)), **metrics})
    return pd.DataFrame.from_records(records)


def frozen_threshold(diagnostics: pd.DataFrame, cfg: DriftConfig) -> dict:
    """Calibrate ONLY on 2012-2017. Quantile is a flag, not a statistical test."""
    val = diagnostics.loc[diagnostics.period.between(cfg.validation_start[:7], cfg.validation_end[:7])]
    if len(val) < 36 or val.period.max() >= cfg.test_start[:7]:
        raise ValueError("insufficient / contaminated validation diagnostics")
    thr = float(np.quantile(val.projector_distance, cfg.threshold_quantile))
    return {
        "distance_threshold": thr,
        "normalized_threshold": float(thr / np.sqrt(2 * cfg.k)),
        "quantile": cfg.threshold_quantile,
        "calibration_period": "2012-01 to 2017-12",
        "calibration_n_months": int(len(val)),
        "method": "empirical validation quantile; NOT a statistical p-value",
        "k": cfg.k,
        "n_assets": 25,
        "lookahead_guard": "threshold does not use dates >=2018-01-01",
        "note": "Large projector distance indicates a diagnostic warning, not identified structural loading drift.",
    }


def annotate_flags(frame: pd.DataFrame, threshold: float) -> pd.DataFrame:
    out = frame.copy()
    out["flag_high_distance"] = out.projector_distance > threshold
    out["phase"] = np.select(
        [out.year <= 2011, out.year <= 2017], ["train", "validation"], default="test")
    return out
