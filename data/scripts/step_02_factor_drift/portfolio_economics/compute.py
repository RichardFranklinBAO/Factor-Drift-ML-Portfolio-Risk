"""Stage 4: exploratory uncertainty + portfolio evaluation on frozen Stage 3 models.
Run: python -m scripts.step_02_factor_drift.portfolio_economics.compute --zip /path/to/25_Portfolios_5x5_Daily_CSV.zip
"""
from __future__ import annotations
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data.load_french import parse_official_zip
from src.data.validate import audit_data, require_pass
from src.eval.stage4_inference import comparisons,yearly_contributions
from src.eval.stage4_gmvp import run_economic_eval,EconomicConfig
from src.eval.stage4_rolling import rolling_k_exploration
from src.eval.stage4_ew_variance import evaluate_ew_one_day
from src.models.stage3 import Stage3Config

ROOT=Path(__file__).resolve().parents[3]

def main():
    p=argparse.ArgumentParser();p.add_argument("--zip",type=Path,required=True)
    p.add_argument("--output",type=Path,default=ROOT/"outputs")
    p.add_argument("--skip-rolling-exploration",action="store_true")
    args=p.parse_args()
    out=args.output
    for sub in ("tables","reports","figures"):(out/sub).mkdir(parents=True,exist_ok=True)
    frame,meta=parse_official_zip(args.zip)
    require_pass(audit_data(frame,meta,"2000-01-01","2025-12-31"))
    recorded=json.loads((ROOT/"outputs/reports/stage3_machine_summary.json").read_text())
    assert meta["zip_sha256"]==recorded["official_zip_sha256"]
    returns=frame.loc["2000":"2025"].copy()
    old=pd.read_csv(ROOT/"outputs/tables/stage3_monthly_oos.csv")
    if set(old.method.unique())!={"Sample-250","LedoitWolf-250","PCA-250","PCA-1500","PCA250-EWMA40","LH1500-EWMA40","SRPCA-prior-EWMA40","GatedSwitch-EWMA40","GatedHold-EWMA40"}:
        raise RuntimeError("Stage 3 model set changed unexpectedly")
    print("1/4: paired monthly loss moving-block bootstraps",flush=True)
    inf=comparisons(old,draws=5000)
    inf.to_csv(out/"tables/stage4_paired_block_bootstrap_ci.csv",index=False)
    contributions=yearly_contributions(old)
    contributions.to_csv(out/"tables/stage4_yearly_loss_contributions.csv",index=False)
    config=EconomicConfig(per_asset_cap=0.15,base_cost_bps_one_way=10.0)
    print("2/5: independent daily fixed equal-weight variance forecast score",flush=True)
    ew_monthly,ew_summary=evaluate_ew_one_day(returns,old)
    ew_monthly.to_csv(out/"tables/stage4_ew_daily_variance_monthly.csv",index=False)
    ew_summary.to_csv(out/"tables/stage4_ew_daily_variance_summary.csv",index=False)
    print("3/5: past-only monthly portfolio optimization",flush=True)
    with threadpool_limits(limits=1):
        daily,monthly,stats,run=run_economic_eval(returns,cfg=config,
            sr_lambda=float(recorded["sr_lambda_selected"]),
            stage3=Stage3Config(k=5,gate_threshold=float(recorded["stage2_distance_threshold_prior_frozen"])))
    # Independent output reconciliation: portfolio reconstruction must recompute
    # exact Stage 3 as-of forecast losses, as sigma is identical.
    predicted=run["fidelity"].merge(old[["period","method","loss_sum"]],on=["period","method"],
                                    suffixes=("_new","_stage3"),validate="one_to_one")
    if len(predicted)!=len(old):raise RuntimeError("Stage3 reconciliation count mismatch")
    absolute=(predicted.loss_sum_new-predicted.loss_sum_stage3).abs()
    maxerr=float(absolute.max())
    if maxerr>1e-7:raise RuntimeError(f"Reproduced covariance differs from Stage 3, max loss delta {maxerr}")
    # Exact direct test: pre-2018 levels are excluded from OOS output.
    assert daily.date.min()=="2018-01-02"
    assert daily.period.nunique()==96
    assert (monthly.min_weight_posttrade>=-1e-9).all() and (monthly.max_weight_posttrade<=0.1500001).all()
    daily.to_csv(out/"tables/stage4_gmvp_daily.csv",index=False)
    monthly.to_csv(out/"tables/stage4_gmvp_monthly.csv",index=False)
    stats.to_csv(out/"tables/stage4_gmvp_metrics_cost_sensitivity.csv",index=False)
    print("4/5: annual rolling k exploration (never called confirmatory)",flush=True)
    if not args.skip_rolling_exploration:
        with threadpool_limits(limits=1):
            rolling,tuning=rolling_k_exploration(returns)
        rolling.to_csv(out/"tables/stage4_exploratory_rolling_k_oos.csv",index=False)
        tuning.to_csv(out/"tables/stage4_exploratory_rolling_k_tuning.csv",index=False)
        agg=[]
        for method,part in rolling.groupby("method"):
            n=part.n_days.sum()
            agg.append({"method":method,"rolling_k_loss":float(part.loss_sum.sum()/n),"n_days":int(n),
                        "chosen_k_by_year": ",".join(f"{int(y)}:{int(k)}" for y,k in part.groupby("year").chosen_k_past_only.first().items())})
        rolling_summary=pd.DataFrame(agg)
        rolling_summary.to_csv(out/"tables/stage4_exploratory_rolling_k_summary.csv",index=False)
    else:rolling_summary=pd.DataFrame()
    print("5/5: figures and audit",flush=True)
    fig,ax=plt.subplots(figsize=(9,4))
    main_inf=inf[(inf.block_months==6)&(inf.reference.isin(["LedoitWolf-250","LH1500-EWMA40"]))].reset_index(drop=True)
    lab=main_inf.model.str.replace("-EWMA40", "",regex=False)+" vs "+main_inf.reference.str.replace("-EWMA40", "",regex=False)
    x=main_inf.mean_daily_loss_diff.to_numpy();left=x-main_inf.ci95_lo.to_numpy();right=main_inf.ci95_hi.to_numpy()-x
    ax.errorbar(x,range(len(x)),xerr=np.vstack([left,right]),fmt="o",capsize=4,color="#1b556d")
    ax.axvline(0,color="black",linestyle="--",linewidth=1)
    ax.set_yticks(range(len(lab)),lab);ax.invert_yaxis();ax.set_xlabel("Daily Gaussian loss difference (positive = gated model worse)")
    ax.set_title("Paired monthly block-bootstrap intervals (6-month blocks; exploratory)")
    fig.tight_layout();fig.savefig(out/"figures/stage4_loss_difference_ci.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4))
    plot=stats[stats.total_cost_bps_per_side==10.].sort_values("annualized_realized_vol_gross")
    ax.bar(plot.method,plot.annualized_realized_vol_gross*100,color="#5a8e9c")
    ax.set_ylabel("Realized annualized portfolio volatility (%)")
    ax.set_title("Constrained GMVP / Equal Weight — OOS gross volatility")
    ax.tick_params(axis="x",rotation=60,labelsize=8)
    fig.tight_layout();fig.savefig(out/"figures/stage4_gmvp_realized_volatility.png",dpi=180);plt.close(fig)
    audit={"stage":"STAGE4_COMPLETED","fixed_ew_daily_forecast_scoring":"Gaussian variance QLIKE + squared error, no drift or GMVP weight confounding","dataset_sha256":meta["zip_sha256"],
         "stage3_same_forecast_max_abs_gaussian_loss_sum_delta":maxerr,
         "stage3_invariant_n_forecasts":len(predicted),"n_oos_months":int(monthly.period.nunique()),
         "n_oos_days":int(daily.date.nunique()),"methods_with_reference":int(stats.method.nunique()),
         "portfolio_config":run["meta"],"ci_design":{
             "bootstrap":"calendar circular moving-block bootstrap of PAIRED monthly loss totals; day-weighted aggregation",
             "block_months_main":6,"block_months_sensitivity":[3,12],"n_replicates":5000,"seed_base":20261107,
             "null_p_values":"NOT calculated; percentile CI and bootstrap sign proportions are descriptive",
             "inferential_status":"EXPLORATORY because Stage3 test outcomes inspected before Stage4", 
             "multiple_comparisons":"not familywise adjusted, avoid significant-superiority claims"},
         "economic_design":"hypothetical investable proxy; 25 FF portfolios not actual frictionless assets",
         "rolling_design":"exploratory annual recalibration 3-year trailing validation, k grid (2,3,5,8), only plain PCA"}
    (out/"reports/stage4_machine_summary.json").write_text(json.dumps(audit,indent=2,ensure_ascii=False)+"\n")
    print("MAIN BOOTSTRAP\n",inf.loc[inf.block_months==6,["model","reference","mean_daily_loss_diff","ci95_lo","ci95_hi"]].to_string(index=False))
    print("EQUAL WEIGHT DAILY VARIANCE SCORE\n",ew_summary.sort_values("daily_ew_qlike").to_string(index=False))
    print("GROSS GMVP & NET COST 10BPS\n",stats.loc[stats.total_cost_bps_per_side==10.].sort_values("annualized_realized_vol_gross")[["method","annualized_realized_vol_gross","realized_over_predicted_risk_ratio","annual_one_way_turnover","cagr_net","max_drawdown_net"]].to_string(index=False))
    if len(rolling_summary): print("ROLLING EXPLORATION\n",rolling_summary.to_string(index=False))
    print("AUDIT FORECAST LOSS MAX DELTA:",maxerr)

if __name__=="__main__":main()
