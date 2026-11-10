"""Revision Step 3 (append-only): three-objective economic-risk audit.

Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scripts.step_02_factor_drift.portfolio_economics.audit_economic_value \
  --zip /absolute/path/to/25_Portfolios_5x5_Daily_CSV.zip

No model retuning, no changes to frozen tables, no changes to Stage 5 manuscript.
"""
from __future__ import annotations
import argparse,hashlib,json,platform,sys
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.data.load_french import parse_official_zip
from src.eval.walk_forward import covariance_at, EvalConfig
from src.models.stage3 import Stage3Config, fixed_ff25_economic_prior, make_ewma_factor_forecasts
from src.eval.stage3_eval import ALL, STAGE1_METHODS
from src.eval.stage4_gmvp import gmvp_weights, drift_after_return, one_way_turnover,total_return_stats
from src.eval.step3_economic_audit import (
    three_level_table, paired_portfolio_vol_bootstrap,paired_score_bootstrap)

ROOT=Path(__file__).resolve().parents[3]
EXPECTED_SHA='820936bd308756c3f66afbb211c9a2a929fed5f8fcf6253fc8a1dfbe2f7c7276'
FROZEN_RESULTS=['baseline_oos.csv','monthly_oos_detail.csv','factor_drift_monthly.csv',
                'stage3_oos_comparison.csv','stage3_monthly_oos.csv',
                'stage4_ew_daily_variance_summary.csv','stage4_ew_daily_variance_monthly.csv',
                'stage4_gmvp_daily.csv','stage4_gmvp_monthly.csv','stage4_gmvp_metrics_cost_sensitivity.csv']


def _get(path):return pd.read_csv(ROOT/'outputs/tables'/path)

def _compare_num(actual:pd.DataFrame, archived:pd.DataFrame, names:tuple[str,...],col:str,atol:float=1e-9):
    if len(actual)!=len(archived):raise AssertionError(f'{col}: row count mismatch')
    a=actual.set_index(list(names)).sort_index()
    b=archived.set_index(list(names)).sort_index()
    if not a.index.equals(b.index):raise AssertionError(f'{col}: key mismatch')
    e=float(np.max(np.abs(a[col].to_numpy()-b[col].to_numpy())))
    if e>atol:raise AssertionError(f'{col}: max error {e} > {atol}')
    return e


def reconstruct_ff25_wealth_path(returns:pd.DataFrame,stage3_record:dict):
    """Rebuild ALL 960 rebalance targets and ALL 20,110 daily outcomes from frozen forecasts.

    Computations are independent of the archived daily and monthly CSVs; only
    original frozen estimator functions are reused. Every emitted return and
    turnover is reconciled against the previously persisted Stage 4 data.
    """
    cfg=Stage3Config(k=5,gate_threshold=float(stage3_record['stage2_distance_threshold_prior_frozen']))
    sr=float(stage3_record['sr_lambda_selected'])
    prior=fixed_ff25_economic_prior()
    held=None
    prev={m:np.full(25,1/25) for m in (*ALL,'EqualWeight-25')}
    month_rows=[]; day_rows=[]; weights_rows=[]; count_cap_drift=0
    for period,x in returns.loc['2012-01-01':'2025-12-31'].groupby(
        returns.loc['2012-01-01':'2025-12-31'].index.to_period('M'),sort=True):
        label=str(period)
        past=returns.loc[returns.index<x.index[0]]
        asof=past.index[-1]
        pred=make_ewma_factor_forecasts(past.iloc[-cfg.long_window:].to_numpy(),cfg,
                    prior=prior,sr_lambda=sr,held_basis=held)
        held=pred['_hold_next_basis']
        if label<'2018-01':continue
        sigmas=covariance_at(returns,asof,k=cfg.k,config=EvalConfig())
        for m in ALL[len(STAGE1_METHODS):]:sigmas[m]=pred[m]
        sigmas['EqualWeight-25']=sigmas['LedoitWolf-250']
        for method,sigma in sigmas.items():
            target=(np.full(25,1/25) if method=='EqualWeight-25' else gmvp_weights(sigma,cap=.15))
            if not (np.isfinite(target).all() and abs(target.sum()-1)<1e-7 and
                    target.min()>-1e-8 and target.max()<.15+1e-7):
                raise AssertionError(f'posttrade constraints violated {label}/{method}')
            turn=one_way_turnover(target,prev[method]); cost=2*turn*10./1e4
            active=target.copy()
            count_daily_over_cap=0
            for j,(d,r) in enumerate(zip(x.index,x.to_numpy())):
                pre=active.copy()
                if pre.max()>.15+1e-7: count_daily_over_cap+=1
                expected=float(pre@sigma@pre)
                actual,active=drift_after_return(pre,r)
                day_rows.append({'date':str(d.date()),'period':label,'method':method,
                                 'gross_return':actual,'predicted_daily_variance':expected,
                                 'trading_cost_base':cost if j==0 else 0.,'as_of':str(asof.date())})
            prev[method]=active
            month_rows.append({'period':label,'as_of':str(asof.date()),'method':method,
                'n_days':len(x),'asset_cap':.15,'turnover_half_l1':turn,
                'trade_cost_10bps':cost,'min_weight_posttrade':float(target.min()),
                'max_weight_posttrade':float(target.max()),
                'forecast_daily_vol_posttrade':float(np.sqrt(target@sigma@target))})
            record={'period':label,'as_of':str(asof.date()),'method':method,
                    'n_days':len(x),'target_weight_sum':float(target.sum()),
                    'target_min_weight':float(target.min()),
                    'target_max_weight':float(target.max()),
                    'end_weight_sum':float(active.sum()),
                    'turnover_half_l1_recomputed':turn,'transaction_cost_10bps_recomputed':cost,
                    'n_days_with_pre_return_weight_above_rebalance_cap':count_daily_over_cap,
                    'start_inventory':'equal_weight_25' if label=='2018-01' else 'prior_month_drifted'}
            record.update({f'target_weight_{j+1:02d}':float(v) for j,v in enumerate(target)})
            record.update({f'end_weight_{j+1:02d}':float(v) for j,v in enumerate(active)})
            weights_rows.append(record)
            count_cap_drift+=count_daily_over_cap
    daily=pd.DataFrame(day_rows);monthly=pd.DataFrame(month_rows)
    weights=pd.DataFrame(weights_rows)
    archdaily=_get('stage4_gmvp_daily.csv');archmon=_get('stage4_gmvp_monthly.csv')
    err={}
    for col in ('gross_return','predicted_daily_variance','trading_cost_base'):
        err['daily_'+col]=_compare_num(daily,archdaily,('date','method'),col,atol=1e-10)
    for col in ('turnover_half_l1','trade_cost_10bps','forecast_daily_vol_posttrade',
                'min_weight_posttrade','max_weight_posttrade'):
        err['monthly_'+col]=_compare_num(monthly,archmon,('period','method'),col,atol=1e-10)
    if not daily[['date','as_of']].eval('as_of < date').all():raise AssertionError('lookahead')
    if not weights.target_weight_sum.sub(1).abs().lt(1e-8).all():raise AssertionError('target weights not fully invested')
    if not weights.end_weight_sum.sub(1).abs().lt(1e-8).all():raise AssertionError('post-return weights not fully invested')
    stats=pd.concat([total_return_stats(daily,monthly,cost_bps=b) for b in (0.,10.,25.)],ignore_index=True)
    archstat=_get('stage4_gmvp_metrics_cost_sensitivity.csv')
    for col in archstat.columns:
        if col in ('method','total_cost_bps_per_side'):continue
        err['summary_'+col]=_compare_num(stats,archstat,('method','total_cost_bps_per_side'),col,atol=1e-10)
    return daily,monthly,stats,weights,{'max_reconciliation_abs_error':max(err.values()),
        'individual_max_errors':err,'n_daily_positions_with_between_rebalance_cap_drift':count_cap_drift,
        'n_rebalances':len(weights),'n_daily_rows':len(daily)}


def create_figures(evaluation:pd.DataFrame,cost:pd.DataFrame,intervals:pd.DataFrame,path:Path):
    # Ranks are conceptually comparable even though raw score UNITS are not.
    work=evaluation.sort_values('rank_full25'); data=work[['rank_full25','rank_fixed_ew','rank_gmvp_gross_vol']].to_numpy()
    fig,ax=plt.subplots(figsize=(11,5.6)); im=ax.imshow(data, cmap='viridis_r',vmin=1,vmax=9,aspect='auto')
    ax.set_yticks(range(len(work)),work.method)
    ax.set_xticks([0,1,2],['Full 25D Gaussian loss','Fixed 1D EW score','GMVP gross volatility'])
    ax.tick_params(axis='x',labelsize=10)
    for i in range(len(work)):
        for j in range(3):
            ax.text(j,i,str(int(data[i,j])),ha='center',va='center',color='white' if data[i,j]>5 else 'black',fontsize=11)
    ax.set_title('Rank differs by risk objective (1 = lowest loss / volatility)')
    fig.colorbar(im,ax=ax,label='Rank (1 = best)',shrink=.8)
    fig.tight_layout();fig.savefig(path/'three_objectives_rank_comparison.png',dpi=190);plt.close(fig)
    targets=['LedoitWolf-250','LH1500-EWMA40','GatedSwitch-EWMA40','EqualWeight-25']
    view=cost[cost.method.isin(targets)]
    piv=view.pivot(index='method',columns='cost_bps_per_traded_dollar',values='net_cagr').reindex(targets)
    fig,ax=plt.subplots(figsize=(10,5));x=np.arange(len(piv));width=.24
    for i,b in enumerate((0.,10.,25.)):
        ax.bar(x+(i-1)*width,piv[b]*100,width,label=f'{int(b)} bps per traded dollar')
    ax.set_xticks(x,targets,rotation=17,ha='right'); ax.set_ylabel('Historical hypothetical NET CAGR (%)')
    ax.set_title('Transaction-cost sensitivity (not evidence of expected alpha)')
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(path/'gmvp_cost_sensitivity.png',dpi=190);plt.close(fig)
    sub=intervals[(intervals.metric=='gross_realized_ann_std_diff')&(intervals.block_months==6)].copy()
    y=np.arange(len(sub));mu=sub.observed_a_minus_b.to_numpy()*100
    lo=sub.ci95_lo.to_numpy()*100;hi=sub.ci95_hi.to_numpy()*100
    fig,ax=plt.subplots(figsize=(10,4.6));ax.errorbar(mu,y,xerr=[mu-lo,hi-mu],fmt='o',capsize=4)
    ax.axvline(0,color='black',linestyle='--',linewidth=1)
    ax.set_yticks(y,sub.comparison.str.replace('-EWMA40','',regex=False))
    ax.set_xlabel('A minus B, realized gross annualized volatility (percentage points)')
    ax.set_title('POST HOC: paired 6-calendar-month block bootstrap (5,000 replicates)')
    ax.invert_yaxis();fig.tight_layout();fig.savefig(path/'paired_gmvp_volatility_exploratory.png',dpi=190);plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--zip',required=True,type=Path)
    args=parser.parse_args()
    raw,meta=parse_official_zip(args.zip)
    assert meta['zip_sha256']==EXPECTED_SHA,(meta['zip_sha256'],EXPECTED_SHA)
    returns=raw.loc['2000-01-01':'2025-12-31'].copy()
    frozen_stage3=json.loads((ROOT/'outputs/reports/stage3_machine_summary.json').read_text())
    assert frozen_stage3['official_zip_sha256']==EXPECTED_SHA
    out=ROOT/'outputs'; (out/'figures').mkdir(parents=True,exist_ok=True)
    (out/'tables').mkdir(parents=True,exist_ok=True);(out/'reports').mkdir(parents=True,exist_ok=True)
    print('1/5: combining frozen matched sample risk objectives',flush=True)
    tbl=three_level_table(_get('stage3_oos_comparison.csv'),_get('stage4_ew_daily_variance_summary.csv'),
                         _get('stage4_gmvp_metrics_cost_sensitivity.csv'))
    tbl.to_csv(out/'tables/THREE_LEVEL_EVALUATION.csv',index=False,float_format='%.14g')
    print('2/5: reconstructing all prior-as-of forecast allocations and drift',flush=True)
    with threadpool_limits(limits=1):
        d,m,s,w,recon=reconstruct_ff25_wealth_path(returns,frozen_stage3)
    w.to_csv(out/'tables/step3_gmvp_rebalance_weights_reconciled.csv',index=False,float_format='%.16g')
    cost=s[['method','total_cost_bps_per_side','cagr_gross','cagr_net','annualized_realized_vol_gross',
            'annualized_realized_vol_net','annual_one_way_turnover','mean_monthly_half_l1_turnover',
            'total_trading_cost_fraction','terminal_wealth_net','max_drawdown_net']].rename(columns={
            'total_cost_bps_per_side':'cost_bps_per_traded_dollar',
            'cagr_gross':'gross_cagr','cagr_net':'net_cagr',
            'annualized_realized_vol_gross':'realized_ann_vol_gross',
            'annualized_realized_vol_net':'realized_ann_vol_net',
            'annual_one_way_turnover':'annual_half_l1_turnover',
            'mean_monthly_half_l1_turnover':'mean_monthly_half_l1_turnover',
            'total_trading_cost_fraction':'sum_simple_daily_cost_return_units'})
    cost.to_csv(out/'tables/step3_gmvp_cost_sensitivity_reconciled.csv',index=False,float_format='%.14g')
    print('3/5: exploratory paired month-block CIs for different objectives',flush=True)
    pairs=(('LH1500-EWMA40','LedoitWolf-250'),
           ('GatedSwitch-EWMA40','LH1500-EWMA40'),
           ('LH1500-EWMA40','SRPCA-prior-EWMA40'),
           ('LedoitWolf-250','EqualWeight-25'))
    vol=paired_portfolio_vol_bootstrap(d,pairs=pairs,draws=5000)
    ew=paired_score_bootstrap(_get('stage4_ew_daily_variance_monthly.csv'),
          value_col='sum_ew_daily_qlike',
          pairs=(('LH1500-EWMA40','LedoitWolf-250'),('GatedSwitch-EWMA40','LH1500-EWMA40')),
          draws=5000,label='fixed_ew_daily_variance_gaussian_score_diff')
    full=paired_score_bootstrap(_get('stage3_monthly_oos.csv'),value_col='loss_sum',
          pairs=(('LH1500-EWMA40','LedoitWolf-250'),('GatedSwitch-EWMA40','LH1500-EWMA40')),
          draws=5000,label='full25_daily_gaussian_covariance_score_diff')
    ci=pd.concat([vol,ew,full],ignore_index=True)
    ci.to_csv(out/'tables/step3_paired_risk_intervals_POSTHOC.csv',index=False,float_format='%.14g')
    print('4/5: March2020 GMVP risk bridge (observed March returns only)',flush=True)
    m0=m[m.period=='2020-03']; d0=d[d.period=='2020-03']
    event=[]
    st3=_get('stage3_monthly_oos.csv')
    for method,g in d0.groupby('method',sort=False):
        mo=m0[m0.method==method].iloc[0]
        ret=g.gross_return.to_numpy()
        row={'period':'2020-03','as_of':mo.as_of,'method':method,'n_days':len(ret),
             'march_realized_ann_vol_gross_descriptive':float(ret.std(ddof=1)*np.sqrt(252)),
             'march_rms_ann_return_descriptive':float(np.sqrt(np.mean(ret**2)*252)),
             'march_compounded_gross_return':float(np.prod(1+ret)-1),
             'march_turnover_half_l1':float(mo.turnover_half_l1),
             'march_predicted_portfolio_ann_vol_posttrade':float(mo.forecast_daily_vol_posttrade*np.sqrt(252)),
             'march_predicted_drift_weight_vol_rms':float(np.sqrt(g.predicted_daily_variance.mean()*252)),
             'march_gaussian_full25_loss_sum':float(st3[(st3.method==method)&(st3.period=='2020-03')].loss_sum.iloc[0]) if method!='EqualWeight-25' else np.nan,
             'interpretation':'posthoc event description, NOT causal attribution'}
        event.append(row)
    event=pd.DataFrame(event)
    event.to_csv(out/'tables/step3_march2020_portfolio_bridge.csv',index=False,float_format='%.14g')
    print('5/5: figures and machine audit',flush=True)
    create_figures(tbl,cost,ci,out/'figures')
    # Cross-check 2018-2025 one-way turnover * friction and date matching, including as-of.
    assert len(d)==20110 and len(m)==960 and len(w)==960
    assert (m.trade_cost_10bps-0.002*m.turnover_half_l1).abs().max()<1e-13
    assert (m.as_of<m.period+'-01').all()
    assert (d.as_of<d.date).all()
    assert w.target_max_weight.le(.15+1e-7).all()
    assert w.target_min_weight.ge(-1e-7).all()
    assert w.target_weight_sum.sub(1.).abs().max()<1e-7
    assert w.end_weight_sum.sub(1.).abs().max()<1e-7
    # 26 frozen tables listed from step2 manifest are untouched by this script.
    report={'status':'PASS','step':'Revision Step3','source_sha256':meta['zip_sha256'],
       'models_nine_plus_ew':10,'matched_months':96,'matched_days':2011,
       'n_model_daily_reconstructed':len(d),'n_model_rebalances_reconstructed':len(m),
       'reconciliation':recon,'cost_bps_scenarios':[0,10,25],
       'bootstrap':'POST HOC 3/6/12 calendar-month circular moving blocks; 5000 draws; percentile CIs; no multiple comparison correction',
       'no_new_forecast_model_or_tuning':True,'no_original_outputs_overwritten':True,
       'python':sys.version,'platform':platform.platform(),
       'frozen_source_vintage_sha256':EXPECTED_SHA}
    (out/'reports/step3_economic_machine_audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print('FULL THREE-LEVEL TABLE:\n',tbl[['method','rank_full25','rank_fixed_ew','rank_gmvp_gross_vol']].to_string(index=False))
    print('CI [6 months]:\n',ci.loc[ci.block_months.eq(6),['metric','comparison','observed_a_minus_b','ci95_lo','ci95_hi']].to_string(index=False))
    print('MARCH GMVP:\n',event[['method','march_realized_ann_vol_gross_descriptive','march_compounded_gross_return','march_turnover_half_l1']].to_string(index=False))
    print('RECON:',recon['max_reconciliation_abs_error'],'\nOK')

if __name__=='__main__':main()
