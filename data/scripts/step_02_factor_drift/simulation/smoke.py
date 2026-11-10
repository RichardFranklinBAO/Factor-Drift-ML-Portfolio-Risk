"""End-to-end structural smoke test only; NEVER official-sample research results.
Run: python -m scripts.step_02_factor_drift.simulation.smoke
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from src.eval.walk_forward import EvalConfig, tune_shared_k, evaluate_months, summarize_oos

ROOT = Path(__file__).resolve().parents[3]


def make_synthetic_returns() -> pd.DataFrame:
    rng = np.random.default_rng(20261107)
    dates = pd.bdate_range('2000-01-03','2025-12-31')
    n, k = 25, 3
    load = rng.normal(0,0.7,size=(n,k))
    shock = rng.normal(size=(len(dates),k))
    # Mechanical regime multipliers; NOT claims about actual market observations.
    regime = np.ones(len(dates))
    regime[(dates.year == 2008) | (dates.year == 2020)] = 2.0
    regime[dates.year == 2022] = 1.5
    eps = rng.normal(size=(len(dates),n))
    data = (shock * (0.012 * regime[:,None])) @ load.T + (eps * (0.008*regime[:,None]))
    return pd.DataFrame(data,index=dates,columns=[f'SYNTHETIC_P{i:02d}' for i in range(1,26)])


def main():
    df = make_synthetic_returns()
    cfg = EvalConfig()
    k, val = tune_shared_k(df.loc[:cfg.validation_end], cfg)
    monthly = evaluate_months(df, start=cfg.test_start,end=cfg.test_end,k=k,config=cfg)
    summary = summarize_oos(monthly,cfg)
    summary.insert(0, 'data_label','SYNTHETIC SOFTWARE TEST - NOT AN EMPIRICAL RESULT')
    outdir=ROOT/'outputs'/'tables'
    outdir.mkdir(parents=True,exist_ok=True)
    summary.to_csv(outdir/'SYNTHETIC_SMOKE_NOT_REAL_DATA.csv',index=False)
    print('SYNTHETIC ONLY: complete 2000-2025 -> validation -> 2018-2025 OOS pipeline')
    print(f'Tuned k (synthetic data only) = {k}; monthly records = {len(monthly)}')
    print(summary[summary.scope=='full_2018_2025'][['method','n_days','oos_gaussian_cov_loss',
       'ew_vol_calibration_realized_over_predicted']].to_string(index=False))

if __name__=='__main__':
    main()
