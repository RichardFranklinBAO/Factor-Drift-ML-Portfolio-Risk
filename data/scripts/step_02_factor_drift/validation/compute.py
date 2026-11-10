"""Stage3 independently-coded strong baselines + gated strategies on official FF25.
Run: python -m scripts.step_02_factor_drift.validation.compute --zip /path/to/25_Portfolios_5x5_Daily_CSV.zip
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from src.data.load_french import parse_official_zip
from src.data.validate import audit_data, require_pass
from src.models.stage3 import Stage3Config
from src.eval.stage3_eval import tune_sr_lambda, stage3_oos, aggregate_oos

ROOT=Path(__file__).resolve().parents[3]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args=parser.parse_args()
    out=args.output
    for sub in ("tables","reports","figures"):
        (out/sub).mkdir(parents=True, exist_ok=True)
    raw, meta = parse_official_zip(args.zip)
    qa=audit_data(raw, meta, "2000-01-01", "2025-12-31")
    require_pass(qa)
    official=raw.loc["2000-01-01":"2025-12-31"].copy()
    recorded=ROOT/"outputs/reports/frozen_k.json"
    frozen=json.loads(recorded.read_text())
    thresholds=json.loads((ROOT/"outputs/reports/frozen_drift_threshold.json").read_text())
    assert frozen["chosen_k"]==5
    assert thresholds["zip_sha256"]==meta["zip_sha256"]
    cfg=Stage3Config(k=int(frozen["chosen_k"]), gate_threshold=float(thresholds["distance_threshold"]))
    with threadpool_limits(limits=1):
        lam, tune=tune_sr_lambda(official, cfg)
        monthly=stage3_oos(official,first_period="2018-01",last_period="2025-12",sr_lambda=lam,stage3=cfg)
    summary=aggregate_oos(monthly)
    tune.to_csv(out/"tables/stage3_validation_sr_lambda.csv",index=False)
    monthly.to_csv(out/"tables/stage3_monthly_oos.csv",index=False)
    summary.to_csv(out/"tables/stage3_oos_comparison.csv",index=False)
    # Paired loss table: positive means competitor worse than reference.
    pivot=monthly.pivot(index="period",columns="method",values="loss_sum")
    days=monthly.groupby("period").n_days.first()
    diff=pivot.sub(pivot["LedoitWolf-250"],axis=0).div(days,axis=0)
    diff.to_csv(out/"tables/stage3_monthly_paired_losses_vs_lw.csv")
    # Strict no-test-tuning record.
    record={
        "execution_status":"STAGE3_RUN_ON_OFFICIAL_DATA",
        "official_zip_sha256":meta["zip_sha256"],
        "dataset":"FF25 VW Size/BM daily, 2000-01 to 2025-12",
        "k_prior_frozen":5,"k_selected_with":"2012-2017 Stage1",
        "stage2_distance_threshold_prior_frozen":cfg.gate_threshold,
        "drift_threshold_selected_with":"2012-2017 Stage2",
        "sr_lambda_candidates_predeclared":list(cfg.sr_lambda_grid),
        "sr_lambda_objective":"validation mean daily Gaussian loss; SRPCA only; 2012-2017",
        "sr_lambda_selected":lam,
        "sr_prior":"25x5 fixed polynomial basis [1,size,book_to_market,size*book_to_market,size^2-book_to_market^2], QR; no returns used",
        "sr_penalty_scaling":"(1-lambda)*sample_cov + lambda*(trace(sample_cov)/25)*prior_projector; independent adaptation, not exact published tuning",
        "factor_risk":"same current 250-day EWMA40 factor covariance and uniform 250-day residual diagonal across 5 EWMA models",
        "stage1_models":"four unchanged 250-day sample, LW, short PCA and 1500-day PCA from Stage1",
        "gate_switch":"current prior month-end distance>frozen threshold? current short basis:current long basis; every month recalculated",
        "gate_hold":"initialize long basis in 2012-01, update held basis to short only upon alert; always update factor variance",
        "final_test":"2018-01 through 2025-12 untouched by tuning",
        "n_test_months":int(monthly.period.nunique()),
        "n_test_days":int(monthly.loc[monthly.method=="LedoitWolf-250"].n_days.sum()),
        "flagged_test_months":monthly.loc[(monthly.method=="GatedHold-EWMA40")&monthly.flag,"period"].tolist(),
        "reproduction_status":"Independently coded analogues; NOT exact replication of 2026 LH-PCA / SR-PCA paper experiments",
        "not_yet_done":["GMVP constraints/cost","block bootstrap confidence intervals", "familywise inference", "higher-dimensional securities", "paper-specific proprietary data"]}
    (out/"reports/stage3_machine_summary.json").write_text(json.dumps(record,indent=2,ensure_ascii=False)+"\n")
    print("FROZEN selected lambda:",lam)
    print("Validation scores:\n",tune.to_string(index=False))
    print("TEST 2018-2025\n",summary.loc[summary.scope=="full_2018_2025"].sort_values("oos_gaussian_cov_loss").to_string(index=False))
    print("Output:", out)

if __name__=="__main__":
    main()
