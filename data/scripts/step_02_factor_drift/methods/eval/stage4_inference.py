"""Monthly paired loss comparisons using calendar-block bootstrapping.

Stage 4 inference is explicitly exploratory: Stage 3 test results had already been
inspected before these intervals were requested. This code DOES NOT turn the
2018-2025 period back into an untouched confirmatory holdout.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def month_matrix(monthly: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    if monthly.duplicated(["period","method"]).any():
        raise ValueError("duplicate month/method")
    piv = monthly.pivot(index="period", columns="method", values="loss_sum").sort_index()
    counts=monthly.groupby("period")["n_days"].agg(["first","nunique"]).loc[piv.index]
    if not (counts["nunique"] == 1).all() or piv.isna().any().any():
        raise ValueError("unequal month day counts or missing methods")
    return piv, counts["first"].to_numpy(dtype=int)


def circular_block_indices(n: int, length: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    """Sample consecutive calendar MONTHS, wraparound, until n months are drawn."""
    if not (1 <= length <= n and draws > 0):
        raise ValueError("invalid circular block bootstrap specification")
    starts = rng.integers(0,n,size=(draws, (n+length-1)//length))
    steps = np.arange(length)[None,None,:]
    return ((starts[:,:,None]+steps)%n).reshape(draws,-1)[:,:n]


def block_boot_ci(monthly_loss_differences: np.ndarray, n_days: np.ndarray, *, block_months: int=6,
                  draws: int=5000, seed: int=20261107) -> dict[str,float]:
    d = np.asarray(monthly_loss_differences, float)
    days = np.asarray(n_days, int)
    if d.ndim != 1 or len(d) != len(days) or not np.isfinite(d).all() or (days <= 0).any():
        raise ValueError("invalid paired monthly loss data")
    idx = circular_block_indices(len(d), block_months, draws, np.random.default_rng(seed))
    resampled=(d[idx].sum(axis=1)/days[idx].sum(axis=1))
    obs=float(d.sum()/days.sum())
    lo,hi=np.quantile(resampled,[0.025,0.975])
    # Approximate two-sided bootstrap sign probability is descriptive, not a
    # null-centered hypothesis bootstrap / multiple-testing adjusted p-value.
    return {"mean_daily_loss_diff":obs,"ci95_lo":float(lo),"ci95_hi":float(hi),
            "bootstrap_prob_diff_positive":float((resampled>0).mean()),
            "block_months":int(block_months),"draws":int(draws),"seed":int(seed),
            "n_months":int(len(days)),"n_days":int(days.sum())}


def comparisons(monthly: pd.DataFrame, references: tuple[str,...]=(
    "LedoitWolf-250","LH1500-EWMA40","SRPCA-prior-EWMA40"),
    *, blocks: tuple[int,...]=(6,3,12), draws: int=5000, seed: int=20261107) -> pd.DataFrame:
    piv, days = month_matrix(monthly)
    candidates=["GatedSwitch-EWMA40","GatedHold-EWMA40"]
    records=[]
    for ref in references:
        for method in candidates:
            if method==ref:
                continue
            diff=(piv[method]-piv[ref]).to_numpy()
            for block in blocks:
                record=block_boot_ci(diff,days,block_months=block,draws=draws,seed=seed+int(block))
                records.append({"model":method,"reference":ref, "interpretation":"positive => gate worse",**record})
    return pd.DataFrame.from_records(records)


def yearly_contributions(monthly: pd.DataFrame, reference: str="LH1500-EWMA40") -> pd.DataFrame:
    pivot, counts=month_matrix(monthly)
    years=np.array([int(key[:4]) for key in pivot.index])
    out=[]
    for method in ("GatedSwitch-EWMA40","GatedHold-EWMA40"):
        delta=(pivot[method]-pivot[reference]).to_numpy()
        for year in np.unique(years):
            mask=years==year
            out.append({"year":int(year),"model":method,"reference":reference,
                        "paired_loss_sum":float(delta[mask].sum()),
                        "year_mean_daily_diff":float(delta[mask].sum()/counts[mask].sum()),
                        "contribution_full_test_daily":float(delta[mask].sum()/counts.sum()),
                        "n_days":int(counts[mask].sum())})
    return pd.DataFrame(out)
