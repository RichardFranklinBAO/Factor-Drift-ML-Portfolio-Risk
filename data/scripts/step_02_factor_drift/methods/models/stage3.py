"""Stage 3: comparable PCA+EWMA factor-risk models, a fixed economic prior,
and two non-oracle diagnostic-gated loading-update policies.

These are transparent independently coded implementations, not exact empirical
replications of 2026 publications. Every model uses only as-of return history.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from src.diagnostics.subspace import pca_loadings
from src.models.cov_baselines import make_spd


@dataclass(frozen=True)
class Stage3Config:
    short_window: int = 250
    long_window: int = 1500
    k: int = 5
    half_life_days: float = 40.0
    gate_threshold: float = 1.540536919622414
    sr_lambda_grid: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.4)


def fixed_ff25_economic_prior() -> np.ndarray:
    """No returns involved: 5x5 size/BM sorting labels, fixed at project start.

    Basis: intercept, ordinal size, ordinal book-to-market, their interaction,
    and size^2 - BM^2. QR removes scaling and guarantees orthonormality.
    Economic basis is a *chosen, disclosed prior*, not published paper's prior.
    """
    size, bm = np.meshgrid(np.arange(-2, 3), np.arange(-2, 3), indexing="ij")
    x, y = size.ravel().astype(float), bm.ravel().astype(float)
    a = np.column_stack([np.ones(25), x, y, x*y, x*x-y*y])
    q, _ = np.linalg.qr(a, mode="reduced")
    assert np.linalg.matrix_rank(a) == 5
    return q


def sr_basis(x: np.ndarray, prior: np.ndarray, lam: float, k: int) -> np.ndarray:
    """Top-k eigenspace of (1-lam) S + lam * scale * (Prior Prior').

    The explicit scale=trace(S)/N is essential for returns in decimal units.
    This parameterization is a covariance-unit-normalized adaptation of the
    projector penalty; it is NOT a claim to match paper's numerical lambda.
    """
    if not 0 <= lam <= 1:
        raise ValueError("lambda must lie in [0,1]")
    x = np.asarray(x, float)
    if len(x) < 3 or not np.isfinite(x).all():
        raise ValueError("finite data with >=3 days required")
    n = x.shape[1]
    if prior.shape != (n, k):
        raise ValueError("prior shape inconsistent")
    if not np.allclose(prior.T@prior, np.eye(k), atol=1e-8):
        raise ValueError("prior not orthonormal")
    s = np.cov(x, rowvar=False, ddof=1)
    scale = float(np.trace(s)/n)
    if scale <= 0:
        raise ValueError("degenerate variance")
    effective = (1-lam)*s + lam*scale*(prior@prior.T)
    vals, vecs = np.linalg.eigh(effective)
    return vecs[:, np.argsort(vals)[-k:]]


def factor_risk_cov(basis: np.ndarray, history: np.ndarray, *, half_life_days: float = 40.0) -> np.ndarray:
    """Uniform 250-day diagonal residuals + EWMA 250-day factor covariance.

    Same implementation is shared by PCA250/PCA1500/SR/gated models; only
    orientation of orthonormal basis differs, and the factor vol estimate is
    updated each decision period regardless of loading update policy.
    """
    x = np.asarray(history, float)
    u = np.asarray(basis, float)
    if x.ndim != 2 or len(x) < 3 or x.shape[1] != u.shape[0]:
        raise ValueError("invalid history/basis")
    if not np.allclose(u.T@u, np.eye(u.shape[1]), atol=1e-8):
        raise ValueError("non-orthonormal basis")
    if not np.isfinite(x).all() or half_life_days <= 0:
        raise ValueError("invalid data or half-life")
    t = len(x)
    # Uniform short-window centering, applied before both factor / residual.
    centered = x - x.mean(axis=0, keepdims=True)
    f = centered @ u
    weights = np.exp(-np.log(2)*(t-1-np.arange(t))/half_life_days)
    weights = weights / weights.sum()
    fcenter = f - np.sum(weights[:,None] * f, axis=0, keepdims=True)
    factor_cov = (fcenter*weights[:,None]).T @ fcenter
    residual = centered - f @ u.T
    residual_var = np.var(residual, axis=0, ddof=1)
    # Fixed floor against singularities, common among factor policies.
    floor = max(float(np.trace(np.cov(x, rowvar=False)) / x.shape[1]) * 1e-6, 1e-14)
    residual_var = np.maximum(residual_var, floor)
    sigma = u@factor_cov@u.T + np.diag(residual_var)
    return make_spd(sigma)


def make_ewma_factor_forecasts(past: np.ndarray, cfg: Stage3Config, *, prior: np.ndarray,
                               sr_lambda: float, held_basis: np.ndarray | None) -> dict[str, np.ndarray]:
    """No state mutation. `held_basis` from strictly preceding decision dates."""
    short = past[-cfg.short_window:]
    long = past[-cfg.long_window:]
    us = pca_loadings(short, cfg.k)[0]
    ul = pca_loadings(long, cfg.k)[0]
    usr = sr_basis(short, prior, sr_lambda, cfg.k)
    from src.diagnostics.subspace import projector_distance
    high = projector_distance(us, ul) > cfg.gate_threshold
    b_hold = us if high else (ul if held_basis is None else held_basis)
    b_switch = us if high else ul
    results = {
        "PCA250-EWMA40": factor_risk_cov(us, short, half_life_days=cfg.half_life_days),
        "LH1500-EWMA40": factor_risk_cov(ul, short, half_life_days=cfg.half_life_days),
        "SRPCA-prior-EWMA40": factor_risk_cov(usr, short, half_life_days=cfg.half_life_days),
        "GatedSwitch-EWMA40": factor_risk_cov(b_switch, short, half_life_days=cfg.half_life_days),
        "GatedHold-EWMA40": factor_risk_cov(b_hold, short, half_life_days=cfg.half_life_days),
    }
    results["_hold_next_basis"] = us if high else b_hold
    results["_alert"] = high
    return results
