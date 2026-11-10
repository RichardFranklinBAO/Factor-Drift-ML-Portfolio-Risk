"""Revision Step 4: descriptive robustness and provenance audit only.

Run: python -m scripts.step_02_factor_drift.validation.audit_robustness --zip PATH/25_Portfolios_5x5_Daily_CSV.zip
Does NOT refit models, tune any rule, amend original CSVs, or use test outcomes to select a model.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.eval.stage4_inference import comparisons, month_matrix
from src.eval.step3_economic_audit import paired_portfolio_vol_bootstrap, paired_score_bootstrap

ROOT = Path(__file__).resolve().parents[3]
OFFICIAL_SHA = '820936bd308756c3f66afbb211c9a2a929fed5f8fcf6253fc8a1dfbe2f7c7276'
BASE_N_FILES = 156
PAIRS = (
    ('LH1500-EWMA40', 'LedoitWolf-250'),
    ('GatedSwitch-EWMA40', 'LH1500-EWMA40'),
    ('LH1500-EWMA40', 'SRPCA-prior-EWMA40'),
    ('LedoitWolf-250', 'EqualWeight-25'),
)

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_csv(filename: str) -> pd.DataFrame:
    return pd.read_csv(ROOT/'outputs'/'tables'/filename)

def same_num_table(actual: pd.DataFrame, expected: pd.DataFrame, keys: list[str], cols: list[str], atol:float=5e-10) -> float:
    a = actual.set_index(keys).sort_index()
    b = expected.set_index(keys).sort_index()
    if not a.index.equals(b.index): raise AssertionError(f'Index mismatch: {keys}')
    delta = max(float(np.max(np.abs(a[col].to_numpy(dtype=float)-b[col].to_numpy(dtype=float)))) for col in cols)
    if delta > atol: raise AssertionError(f'Numeric mismatch {keys} {delta}')
    return delta

def check_frozen_comparisons():
    raw = load_csv('stage3_monthly_oos.csv')
    boot = comparisons(raw, draws=5000)
    old = load_csv('stage4_paired_block_bootstrap_ci.csv')
    bdiff = same_num_table(boot, old, ['model','reference','block_months'],
        ['mean_daily_loss_diff','ci95_lo','ci95_hi','bootstrap_prob_diff_positive'], 1e-12)
    daily = load_csv('stage4_gmvp_daily.csv')
    vol = paired_portfolio_vol_bootstrap(daily, pairs=PAIRS, draws=5000)
    ew = paired_score_bootstrap(load_csv('stage4_ew_daily_variance_monthly.csv'),
        value_col='sum_ew_daily_qlike',
        pairs=(('LH1500-EWMA40','LedoitWolf-250'),('GatedSwitch-EWMA40','LH1500-EWMA40')),
        draws=5000, label='fixed_ew_daily_variance_gaussian_score_diff')
    full = paired_score_bootstrap(raw,value_col='loss_sum',
        pairs=(('LH1500-EWMA40','LedoitWolf-250'),('GatedSwitch-EWMA40','LH1500-EWMA40')),
        draws=5000,label='full25_daily_gaussian_covariance_score_diff')
    all_new = pd.concat([vol,ew,full],ignore_index=True)
    old2 = load_csv('step3_paired_risk_intervals_POSTHOC.csv')
    vdiff=same_num_table(all_new,old2,['comparison','metric','block_months'],
        ['observed_a_minus_b','ci95_lo','ci95_hi','bootstrap_probability_a_minus_b_positive'],1e-12)
    # A narrow subset useful to inspect, deliberately no hypothesis-test p-value.
    boot_export=boot[['model','reference','block_months','mean_daily_loss_diff','ci95_lo','ci95_hi']].copy()
    boot_export['status']='ARCHIVED_REPRODUCED_POSTHOC_EXPLORATORY'
    vol_export=vol[['comparison','block_months','observed_a_minus_b','ci95_lo','ci95_hi']].copy()
    vol_export['status']='ARCHIVED_REPRODUCED_POSTHOC_EXPLORATORY'
    return bdiff,vdiff,boot_export,vol_export

def check_alerts():
    event = load_csv('alert_event_attribution.csv')
    diag = load_csv('factor_drift_monthly.csv')
    monthly = load_csv('stage3_monthly_oos.csv')
    threshold = json.loads((ROOT/'outputs/reports/frozen_drift_threshold.json').read_text())['distance_threshold']
    test=diag[diag.phase=='test'].copy().sort_values('period')
    assert len(test)==96 and int(test.flag_high_distance.sum())==7
    assert len(event)==7
    assert (np.abs(event.frozen_threshold.to_numpy()-threshold)<1e-11).all()
    assert (event.projector_distance > threshold).all()
    assert list(event.period)==list(test.loc[test.flag_high_distance,'period'])
    piv,days=month_matrix(monthly)
    delta=(piv['GatedSwitch-EWMA40']-piv['LH1500-EWMA40'])
    assert (delta[~delta.index.isin(event.period)].abs()<1e-10).all()
    assert abs(float(delta.sum())-2594.988126)<0.005
    assert abs(float(delta.loc['2020-03'])-2478.921686)<0.005
    assert np.allclose(event.set_index('period').gate_minus_long_loss_sum.loc[delta.index.intersection(event.period)],
                      delta.loc[delta.index.intersection(event.period)],atol=1e-9)
    # Clusters represent runs of consecutive calendar months, not independent shocks.
    date=pd.to_datetime(event.period+'-01')
    event=event.copy()
    event['cluster_id']=(date.dt.year.mul(12).add(date.dt.month).diff().fillna(99).ne(1)).cumsum()
    event['margin_pct_of_threshold']=100*(event.projector_distance-threshold)/threshold
    event['empirical_test_percentile_leq']=event.projector_distance.map(lambda v:100*float((test.projector_distance<=v).mean()))
    event['POSTHOC_not_new_gate']=True
    grouped=event.groupby('cluster_id').agg(first=('period','first'),last=('period','last'),
        n_alert_months=('period','size'),net_excess_loss=('gate_minus_long_loss_sum','sum')).reset_index()
    # Leave-one-month analysis uses the full fixed evaluations; NOT choosing a model.
    loo=[]
    nday=days.sum()
    for period in piv.index:
        dsum=delta.sum()-delta.loc[period]
        omitted=int(days[piv.index.get_loc(period)])
        loo.append({'omitted_month':period,'n_days_remaining':int(nday-omitted),
                    'gated_minus_long_mean_daily_loss_remaining':float(dsum/(nday-omitted)),
                    'note':'POSTHOC_DESCRIPTIVE_NOT_MODEL_SELECTION'})
    loo=pd.DataFrame(loo)
    x=event.set_index('period').loc['2020-03']
    stats={
      'n_test_months':96, 'n_alert_months':7, 'alert_rate':7/96,
      'n_adjacent_alert_clusters':len(grouped),
      'main_threshold':float(threshold),'march2020_distance':float(x.projector_distance),
      'march2020_margin':float(x.distance_above_threshold),
      'march2020_margin_percent_threshold':float(x.margin_pct_of_threshold),
      'net_full_period_excess_loss_sum':float(delta.sum()),
      'march2020_excess_loss_sum':float(delta.loc['2020-03']),
      'march_share_net_excess':float(delta.loc['2020-03']/delta.sum()),
      'remaining_95_month_loss_sum':float(delta.sum()-delta.loc['2020-03']),
      'remaining_95_month_daily_avg':float((delta.sum()-delta.loc['2020-03'])/(nday-days[piv.index.get_loc('2020-03')])),
      'full_mean_daily_difference':float(delta.sum()/nday),
      'mean_test_distance':float(test.projector_distance.mean()),
      'median_test_distance':float(test.projector_distance.median()),
      'max_test_distance':float(test.projector_distance.max()),
      'near_threshold_alerts_margin_lt_0p005':int((event.distance_above_threshold<0.005).sum()),
    }
    return event, grouped, loo, stats

def check_simulation():
    paths=load_csv('diagnostic_simulation_by_path.csv')
    summ=load_csv('diagnostic_simulation.csv')
    exact=load_csv('simulation_exact_binomial_ci.csv')
    assert len(paths)==320
    assert paths.groupby('scenario').size().eq(80).all()
    assert paths.n_pre_decisions.eq(11).all() and paths.n_post_decisions.eq(18).all()
    assert paths.seed.nunique()==320
    out=[]
    for _,old in summ.iterrows():
        s=old.scenario
        g=paths[paths.scenario==s]
        dec=float(g.post_trigger_rate.mean())
        any_rate=float(g.post_ever_triggered.mean())
        fw=float(g.exploratory_familywise_post_ever_triggered.mean())
        assert abs(dec-float(old.post_trigger_rate_per_decision))<1e-12
        assert abs(any_rate-float(old.post_ever_triggered_rate))<1e-12
        assert abs(fw-float(old.EXPLORATORY_familywise_post_any_rate))<1e-12
        success=int(g.post_ever_triggered.sum())
        frozen_exact=exact[(exact.scenario==s)&(exact.rule=='primary_any_post')].iloc[0]
        assert int(frozen_exact.successes)==success
        out.append({'scenario':s,'n_paths':len(g),'n_pre_decisions_per_path':11,
                    'n_post_decisions_per_path':18,
                    'pre_false_alarm_rate_per_decision':float(g.pre_false_alarm_rate.mean()),
                    'post_alarm_rate_per_decision':dec,'post_any_alarm_paths':success,
                    'post_any_alarm_rate':any_rate,
                    'post_any_pathwise_exact95ci_low':float(frozen_exact['95pct_exact_binomial_CI_low']),
                    'post_any_pathwise_exact95ci_high':float(frozen_exact['95pct_exact_binomial_CI_high']),
                    'exploratory_familywise_any_rate':fw,
                    'median_lag_days_given_post_detection':float(g.post_first_trigger_delay_trading_days.median()) if bool(old.true_loading_change) else np.nan,
                    'status':'FROZEN_SIMULATION_RECHECK_NOT_REAL_MARKET_IDENTIFICATION'})
    meta=json.loads((ROOT/'outputs/reports/simulation_protocol.json').read_text())
    assert meta['calibration_n_paths']==160 and meta['evaluation_n_paths_per_scenario']==80
    return pd.DataFrame(out),meta

def save_figures(event:pd.DataFrame,boot:pd.DataFrame,vol:pd.DataFrame,path:Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9.0,4.4))
    x=np.arange(len(event));y=event.margin_pct_of_threshold.to_numpy();
    ax.bar(x,y)
    ax.set_xticks(x,event.period,rotation=30,ha='right')
    ax.set_ylabel('Above frozen threshold (% of threshold)')
    ax.set_title('Seven FF25 alert-month margins — POST HOC DESCRIPTION')
    ax.grid(axis='y',alpha=.25);fig.tight_layout()
    fig.savefig(path/'step4_alert_threshold_margins.png',dpi=180);plt.close(fig)
    sel=boot[(boot.reference=='LH1500-EWMA40')&(boot.model=='GatedSwitch-EWMA40')].sort_values('block_months')
    fig,ax=plt.subplots(figsize=(8.0,4.0))
    xx=np.arange(len(sel));mu=sel.mean_daily_loss_diff.to_numpy()
    ax.errorbar(xx,mu,yerr=np.stack((mu-sel.ci95_lo.to_numpy(),sel.ci95_hi.to_numpy()-mu)),fmt='o',capsize=5)
    ax.axhline(0,ls='--',color='black',lw=1)
    ax.set_xticks(xx,[f'{b} months' for b in sel.block_months])
    ax.set_ylabel('Mean daily 25D Gaussian loss difference (Gate − Long)')
    ax.set_title('Existing paired block intervals, rechecked — POST HOC')
    ax.grid(axis='y',alpha=.25);fig.tight_layout()
    fig.savefig(path/'step4_bootstrap_block_sensitivity.png',dpi=180);plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--zip',type=Path,required=True)
    p=parser.parse_args()
    if sha256(p.zip)!=OFFICIAL_SHA:raise AssertionError('Frozen official raw ZIP SHA256 mismatch')
    print('Step4 1/4 verify archived 3/6/12 block bootstrap outputs',flush=True)
    bd,vd,loss,port=check_frozen_comparisons()
    print('Step4 2/4 audit seven FF25 alerts and March leverage',flush=True)
    alerts, clusters, loo, real=check_alerts()
    print('Step4 3/4 audit four known-DGP simulations and pathwise errors',flush=True)
    sim,sim_meta=check_simulation()
    print('Step4 4/4 write ADDITIVE outputs; no frozen file overwritten',flush=True)
    tbl=ROOT/'outputs/tables';fig=ROOT/'outputs/figures';rpt=ROOT/'outputs/reports'
    for x in (tbl,fig,rpt):x.mkdir(parents=True,exist_ok=True)
    alerts.to_csv(tbl/'step4_alert_margins_POSTHOC.csv',index=False,float_format='%.15g')
    clusters.to_csv(tbl/'step4_alert_clusters_POSTHOC.csv',index=False,float_format='%.15g')
    loo.to_csv(tbl/'step4_leave_one_month_POSTHOC.csv',index=False,float_format='%.15g')
    loss.to_csv(tbl/'step4_reproduced_loss_bootstrap_POSTHOC.csv',index=False,float_format='%.15g')
    port.to_csv(tbl/'step4_reproduced_portfolio_bootstrap_POSTHOC.csv',index=False,float_format='%.15g')
    sim.to_csv(tbl/'step4_reproduced_simulation_summary.csv',index=False,float_format='%.15g')
    save_figures(alerts,loss,port,fig)
    summary={'scope':'REVISION_STEP4_ONLY','original_dataset_sha256':OFFICIAL_SHA,
      'original_research_csvs_frozen':True,
      'boot_loss_ci_max_abs_diff':bd,'boot_port_and_score_ci_max_abs_diff':vd,
      'real_diagnostic':real,'sim_calibration_rule':sim_meta,
      'intervals_status':'EXPLORATORY_POSTHOC, conditional frozen paths; not multi-comparison-adjusted',
      'test_retuning':False,'new_model_fit':False}
    (rpt/'step4_machine_audit.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({'bootstrap_loss_max_delta':bd,'bootstrap_other_max_delta':vd,
            'alerts':real,'simulation':sim[['scenario','post_alarm_rate_per_decision','post_any_alarm_rate']].to_dict(orient='records')},indent=2),flush=True)

if __name__=='__main__':main()
