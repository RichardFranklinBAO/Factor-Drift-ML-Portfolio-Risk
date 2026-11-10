"""Independent Stage4 official-data integrity + no-lookahead + accounting checks."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from src.data.load_french import parse_official_zip
from src.eval.walk_forward import covariance_at,EvalConfig
from src.models.stage3 import Stage3Config,fixed_ff25_economic_prior,make_ewma_factor_forecasts
from src.eval.stage4_gmvp import gmvp_weights

ROOT=Path(__file__).resolve().parents[3]

def main():
    p=argparse.ArgumentParser();p.add_argument('--zip',type=Path,required=True)
    args=p.parse_args()
    raw,meta=parse_official_zip(args.zip)
    returns=raw.loc["2000":"2025"].copy()
    path=ROOT/'outputs'
    mon=pd.read_csv(path/'tables/stage4_gmvp_monthly.csv')
    daily=pd.read_csv(path/'tables/stage4_gmvp_daily.csv')
    summary=pd.read_csv(path/'tables/stage4_gmvp_metrics_cost_sensitivity.csv')
    b=pd.read_csv(path/'tables/stage4_paired_block_bootstrap_ci.csv')
    old=pd.read_csv(path/'tables/stage3_monthly_oos.csv')
    ew=pd.read_csv(path/'tables/stage4_ew_daily_variance_summary.csv')
    stages=json.loads((path/'reports/stage3_machine_summary.json').read_text())
    assert meta['zip_sha256']==stages['official_zip_sha256']
    assert len(mon)==960 and len(daily)==20110 and mon.period.nunique()==96
    assert set(ew.method)==set(old.method)
    assert daily.groupby('method').date.nunique().eq(2011).all()
    assert (mon.as_of<mon.period+'-01').all()
    assert (daily.as_of<daily.date).all()
    assert (mon.max_weight_posttrade<=0.15+1e-7).all()
    assert (mon.min_weight_posttrade>=-1e-7).all()
    assert np.allclose(mon.trade_cost_10bps,mon.turnover_half_l1*.002,atol=1e-12)
    assert summary.groupby('method').total_cost_bps_per_side.nunique().eq(3).all()
    c=summary.pivot(index='method',columns='total_cost_bps_per_side',values='terminal_wealth_net')
    assert (c[0]>=c[10]).all() and (c[10]>=c[25]).all()
    assert set(b.block_months)=={3,6,12}
    # As-of signal invariant to a severe FUTURE shock. Checks ALL 9 model
    # covariances and GMVP weights on known 2020-02-28 asof.
    cutoff=pd.Timestamp('2020-02-28')
    modified=returns.copy()
    modified.loc[modified.index>cutoff]=np.clip(modified.loc[modified.index>cutoff]*7,-.9,3)
    flags=[]
    with threadpool_limits(limits=1):
        for obj in (returns,modified):
            a=covariance_at(obj,cutoff,k=5,config=EvalConfig())
            hist=obj.loc[:cutoff].iloc[-1500:].to_numpy()
            sg=Stage3Config(k=5,gate_threshold=float(stages['stage2_distance_threshold_prior_frozen']))
            preds=make_ewma_factor_forecasts(hist,sg,prior=fixed_ff25_economic_prior(),
               sr_lambda=float(stages['sr_lambda_selected']),held_basis=None)
            for name,mat in preds.items():
                if not name.startswith('_'):a[name]=mat
            w={name:gmvp_weights(sigma) for name,sigma in a.items()}
            flags.append((a,w,bool(preds['_alert'])))
    a,b_=flags
    assert a[2]==b_[2]
    maxdiff=max(float(np.max(np.abs(a[0][key]-b_[0][key]))) for key in a[0]);
    maxwdiff=max(float(np.max(np.abs(a[1][key]-b_[1][key]))) for key in a[1]);
    assert maxdiff<1e-15 and maxwdiff<1e-12
    record={'status':'PASS', 'dataset_sha256':meta['zip_sha256'],
        'oos_months':96,'daily_obs_each_method':2011,'model_strategy_count':10,
        'frozen_stage3_model_count':9,'economic_monthly_rows':len(mon),'daily_rows':len(daily),
        'modified_future_start':'2020-03-02','forecast_asof':'2020-02-28',
        'max_future_perturbation_sigma_delta':maxdiff,
        'max_future_perturbation_gmvp_weight_delta':maxwdiff,
        'turnover_cost_reconciles':True,'friction_cost_ordering':True,
        'bootstrap_blocks':[3,6,12],'unit_test_run_separately':True}
    (path/'reports/stage4_official_integration_checks.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))
if __name__=='__main__':main()
