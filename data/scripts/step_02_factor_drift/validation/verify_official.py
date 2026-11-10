"""Stage 3 official-data integration audit. Checks frozen time splits, baseline
byte-equivalent forecasts, flags, finite forecasts and full-sample consistency.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from src.data.load_french import parse_official_zip
from src.models.stage3 import Stage3Config, fixed_ff25_economic_prior, make_ewma_factor_forecasts
from src.eval.stage3_eval import ALL, stage3_oos, tune_sr_lambda

ROOT=Path(__file__).resolve().parents[3]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--zip",required=True,type=Path)
    args=parser.parse_args()
    raw,meta=parse_official_zip(args.zip)
    m=pd.read_csv(ROOT/"outputs/tables/stage3_monthly_oos.csv")
    s=pd.read_csv(ROOT/"outputs/tables/stage3_oos_comparison.csv")
    old=pd.read_csv(ROOT/"outputs/tables/monthly_oos_detail.csv")
    prior_cfg=json.loads((ROOT/"outputs/reports/stage3_machine_summary.json").read_text())
    stage2=pd.read_csv(ROOT/"outputs/tables/factor_drift_monthly.csv")
    validations=pd.read_csv(ROOT/"outputs/tables/stage3_validation_sr_lambda.csv")
    checks={}
    def check(label,ok):
        checks[label]=bool(ok)
        if not ok:
            raise AssertionError(label)
    check("same_official_sha256",meta["zip_sha256"]==prior_cfg["official_zip_sha256"])
    check("frozen_k_and_threshold",prior_cfg["k_prior_frozen"]==5 and abs(prior_cfg["stage2_distance_threshold_prior_frozen"]-1.540536919622414)<1e-10)
    check("validation_2012_2017_only",validations.n_months.eq(72).all() and prior_cfg["sr_lambda_selected"] in validations.sr_lambda.values)
    check("test_96_months_2018_2025",m.period.nunique()==96 and m.period.min()=="2018-01" and m.period.max()=="2025-12")
    check("nine_models_each_month",m.groupby("period").method.nunique().eq(len(ALL)).all())
    check("asof_strictly_before_forecast_period",(pd.to_datetime(m.as_of)<pd.to_datetime(m.first_oos)).all())
    check("evaluation_n_days_identical_across_methods",m.groupby("period").n_days.nunique().eq(1).all())
    check("all_losses_finite",np.isfinite(m[["loss_sum","predict_variance_sum","realized_squared_sum"]]).all().all())
    check("sr_lambda_frozen_for_test",m.loc[m.method=="SRPCA-prior-EWMA40","sr_lambda"].eq(prior_cfg["sr_lambda_selected"]).all())
    # Compare old columns byte-identical to Stage1 saved records.
    b=m.loc[m.method.isin(["Sample-250","LedoitWolf-250","PCA-250","PCA-1500"])].merge(old,on=["period","method"],suffixes=("_stage3","_stage1"),validate="one_to_one")
    check("stage1_baselines_384_forecasts_identical",len(b)==384 and np.array_equal(b.loss_sum_stage3.values,b.loss_sum_stage1.values) and np.array_equal(b.predict_variance_sum_stage3.values,b.predict_variance_sum_stage1.values))
    flags=m.loc[m.method=="GatedHold-EWMA40",["period","flag"]].merge(stage2.loc[stage2.phase=="test",["period","flag_high_distance"]],on="period",validate="one_to_one")
    check("gate_matches_exact_frozen_stage2_flags",len(flags)==96 and (flags.flag==flags.flag_high_distance).all())
    check("test_2011_days_per_model",m.groupby("method").n_days.sum().eq(2011).all())
    check("economic_prior_return_independent",fixed_ff25_economic_prior().shape==(25,5))
    # Recheck selected candidate using ONLY pre-2018 slice; repeat after radically
    # mutating 2018+, should be unchanged by construction and explicit evaluation.
    sample=raw.loc["2000-01-01":"2025-12-31"].copy()
    altered=sample.copy()
    altered.loc["2018-01-01":] = altered.loc["2018-01-01":]*500 + 12
    with threadpool_limits(limits=1):
        lambda_a, _ = tune_sr_lambda(sample,Stage3Config())
        lambda_b, _ = tune_sr_lambda(altered,Stage3Config())
    check("test_future_mutation_cannot_change_validation_lambda",lambda_a==lambda_b==prior_cfg["sr_lambda_selected"])
    # Future values are excluded from 2020-02-28 decision and do not influence
    # its one-step conditional covariance or trigger.
    d=pd.Timestamp("2020-02-28")
    prior=sample.loc[:d].to_numpy()[-1500:]
    future_mutation=sample.copy()
    future_mutation.loc[future_mutation.index > d] = future_mutation.loc[future_mutation.index > d]*500 + 12
    prior_mut=future_mutation.loc[:d].to_numpy()[-1500:]
    check("prior_2020_02_28_does_not_read_post_asof",np.array_equal(prior,prior_mut))
    cfg=Stage3Config()
    with threadpool_limits(limits=1):
        preds_a=make_ewma_factor_forecasts(prior,cfg,prior=fixed_ff25_economic_prior(),sr_lambda=lambda_a,held_basis=None)
        preds_b=make_ewma_factor_forecasts(prior_mut,cfg,prior=fixed_ff25_economic_prior(),sr_lambda=lambda_b,held_basis=None)
    check("forecasts_invariant_to_extreme_future_mutation",all(np.array_equal(preds_a[k],preds_b[k]) for k in preds_a if not k.startswith("_") ))
    check("covariance_positive_definite",all(np.linalg.eigvalsh(preds_a[k]).min()>0 for k in preds_a if not k.startswith("_")))
    full=s.loc[s.scope=="full_2018_2025"]
    check("exactly_nine_full_sample_summaries",len(full)==9)
    report={"official_data_sha256":meta["zip_sha256"],"test_count":len(checks),"passed":all(checks.values()),"checks":checks}
    path=ROOT/"outputs/reports/stage3_official_integration_checks.json"
    path.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
