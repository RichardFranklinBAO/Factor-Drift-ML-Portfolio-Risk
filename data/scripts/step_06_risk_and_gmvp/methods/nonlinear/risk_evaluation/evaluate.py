"""RISK risk evaluation on immutable FORECAST forecast matrices.

Exactly 96 previously inspected FF25 target months, 2018--2025. All results
are explicitly retrospective/exploratory, NEVER a freshly sealed holdout.
2018--2025 outcomes cannot enter FORECAST fitting, and 2026 is quarantined.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import platform
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular

from src.data.load_french import parse_official_zip
from src.nonlinear.forecasting.construct import MODELS, EXPECTED_FF25_COLUMNS
from src.nonlinear.risk_evaluation.preflight import gaussian_one, verify_lock, sha
from src.eval.stage4_gmvp import (
    gmvp_weights, drift_after_return, one_way_turnover,
    total_return_stats,
)

MTHS=pd.period_range('2018-01','2025-12',freq='M').astype(str).tolist()
COMPARATORS=['LedoitWolf-250','LH1500-EWMA40']
ALL_MODELS=list(MODELS)+COMPARATORS


def source_returns(rawzip:Path) -> pd.DataFrame:
    raw,_=parse_official_zip(rawzip)
    x=raw.loc['2018-01-01':'2025-12-31'].copy()
    if tuple(x.columns)!=EXPECTED_FF25_COLUMNS or len(x)!=2011 or x.isna().any().any():
        raise ValueError('FF25 test-period days/portfolio identity changed')
    if x.index.to_period('M').astype(str).unique().tolist()!=MTHS:
        raise ValueError('96 months mismatch')
    return x


def covariance_by_month(root:Path) -> dict[str, dict[str,np.ndarray]]:
    f=root/'outputs/nonlinear/forecasts'
    hyb=np.load(f/'FORECAST_COVARIANCE_MATRICES_2018_2025.npy',allow_pickle=False)
    hym=pd.read_csv(f/'FORECAST_COVARIANCE_MATRICES_METADATA.csv')
    comp=np.load(f/'FORECAST_FROZEN_ORIGINAL_COMPARATORS.npy',allow_pickle=False)
    cpm=pd.read_csv(f/'FORECAST_FROZEN_ORIGINAL_COMPARATORS_METADATA.csv')
    if hyb.shape!=(1152,25,25) or comp.shape!=(192,25,25):raise ValueError('Matrix count/dimension')
    out={m:{} for m in MTHS}
    for mat,meta,kind in [(hyb,hym,'hybrid'),(comp,cpm,'comparator')]:
        if len(mat)!=len(meta):raise ValueError(f'{kind} metadata not matched to tensor')
        for r,s in zip(meta.itertuples(),mat):
            if r.target_month not in out:raise ValueError('Extra covariance month')
            if r.model in out[r.target_month]:raise ValueError('Duplicate matrix')
            if r.model not in (MODELS if kind=='hybrid' else COMPARATORS):raise ValueError('Unexpected model')
            # Fully validate frozen SPD, but do NOT repair.
            if s.shape!=(25,25) or not np.isfinite(s).all() or not np.allclose(s,s.T,rtol=0,atol=1e-12):
                raise ValueError('Frozen matrix nonsymmetric/bad')
            np.linalg.cholesky(s)
            out[r.target_month][r.model]=s
    for month,v in out.items():
        if set(v)!=set(ALL_MODELS):raise ValueError(f'Incomplete {month} covariances')
    return out


def marginal_scores(root:Path, floor:float):
    f=root/'outputs/nonlinear/forecasts/FORECAST_MARGINAL_FORECASTS_2018_2025.csv'
    panel=root/'outputs/nonlinear/tables/FEATURE_ML_PANEL.csv'
    pred=pd.read_csv(f)
    if len(pred)!=28800 or pred.model.nunique()!=12:raise ValueError('FORECAST marginal row count invalid')
    # Read only approved historical periods, no 2026 outcomes.
    targets=pd.read_csv(panel,usecols=['portfolio_id','portfolio_order','target_month','target_variance','sample_split'])
    targets=targets[targets.target_month.ge('2018-01') & targets.target_month.le('2025-12')].copy()
    if len(targets)!=2400 or targets.target_variance.le(0).any():raise ValueError('Frozen marginal targets invalid')
    if pred.duplicated(['model','target_month','portfolio_order']).any():raise ValueError('forecast duplicate')
    merged=pred.merge(targets,on=['target_month','portfolio_order','portfolio_id'],how='left',validate='many_to_one')
    if len(merged)!=28800 or merged.target_variance.isna().any():raise ValueError('FEATURE-FORECAST target key mismatch')
    v=merged.prediction_variance.to_numpy(float)
    y=merged.target_variance.to_numpy(float)
    if np.any(v<floor) or np.any(~np.isfinite(v)) or np.any(y<=0):raise ValueError('Variance positivity failed')
    merged['qlike']=np.log(v)+y/v
    merged['absolute_error']=np.abs(y-v)
    merged['squared_error']=(y-v)**2
    monthly=merged.groupby(['model','target_month'],sort=True).agg(
        qlike=('qlike','mean'),mae=('absolute_error','mean'),mse=('squared_error','mean'),
        n_portfolios=('portfolio_id','size'),n_clipped=('was_clipped','sum')
    ).reset_index()
    if len(monthly)!=1152 or monthly.n_portfolios.ne(25).any():raise ValueError('Unbalanced marginal panels')
    summary=monthly.groupby('model',sort=False).agg(qlike=('qlike','mean'),variance_mae=('mae','mean'),
        variance_mse=('mse','mean'),n_months=('target_month','nunique'),n_clipped=('n_clipped','sum')).reset_index()
    summary['rank_qlike']=summary.qlike.rank(method='min').astype(int)
    summary=summary.sort_values('qlike').reset_index(drop=True)
    return merged,monthly,summary


def full_covariance_scores(x:pd.DataFrame, sigmas:dict):
    rows=[]; fixed=[]; monthly=[]; means={}
    ew=np.ones(25)/25
    for month in MTHS:
        rv=x.loc[x.index.to_period('M')==pd.Period(month)].to_numpy(float)
        dates=x.loc[x.index.to_period('M')==pd.Period(month)].index
        d=len(rv)
        if d==0:raise ValueError('No test returns')
        for model in ALL_MODELS:
            S=sigmas[month][model]
            logdet,q=gaussian_one(S,rv.T)
            q=np.asarray(q,dtype=float)
            loss=q+logdet
            if np.any(~np.isfinite(loss)) or not np.isfinite(logdet):raise ValueError(f'NONFINITE TEST SCORE {month} {model}')
            v=float(ew@S@ew)
            scalar_r=rv@ew
            loss1=np.log(v)+scalar_r**2/v
            if not np.isfinite(loss1).all():raise ValueError('nonfinite EW risk score')
            for k,date in enumerate(dates):
                rows.append({'date':str(date.date()),'month':month,'model':model,
                    'logdet':float(logdet),'quadratic':float(q[k]),'gaussian_loss':float(loss[k])})
                fixed.append({'date':str(date.date()),'month':month,'model':model,
                    'equalweight_variance_pred':v,'equalweight_realized_return':float(scalar_r[k]),
                    'equalweight_qlike':float(loss1[k]),
                    'equalweight_variance_sq_error':float((scalar_r[k]**2-v)**2)})
            monthly.append({'month':month,'model':model,'n_days':d,'logdet_sum':float(logdet*d),
              'quadratic_sum':float(q.sum()),'loss_sum':float(loss.sum()),'mean_daily_loss':float(loss.mean()),
              'equalweight_loss_sum':float(loss1.sum()),'equalweight_loss_daily_mean':float(loss1.mean())})
    D=pd.DataFrame(rows);E=pd.DataFrame(fixed); M=pd.DataFrame(monthly)
    if len(D)!=14*2011 or len(E)!=14*2011 or len(M)!=14*96:raise ValueError('Full scoring missing rows')
    summary=M.groupby('model',sort=False).agg(n_days=('n_days','sum'),n_months=('month','nunique'),
             loss_sum=('loss_sum','sum'),equal_month_mean_loss=('mean_daily_loss','mean'),
             ew_loss_sum=('equalweight_loss_sum','sum')).reset_index()
    summary['mean_daily_gaussian_loss']=summary.loss_sum/summary.n_days
    summary['mean_daily_equalweight_score']=summary.ew_loss_sum/summary.n_days
    summary['rank_gaussian_loss']=summary.mean_daily_gaussian_loss.rank(method='min').astype(int)
    summary=summary.sort_values('mean_daily_gaussian_loss').reset_index(drop=True)
    year=M.assign(year=M.month.str.slice(0,4)).groupby(['model','year'],sort=True).agg(
        n_days=('n_days','sum'),loss_sum=('loss_sum','sum')).reset_index()
    year['mean_daily_loss']=year.loss_sum/year.n_days
    return D,E,M,summary,year


def economic_outcomes(x:pd.DataFrame,sigmas:dict):
    prev={model:np.ones(25)/25 for model in ALL_MODELS}
    daily=[];monthly=[];weights=[]
    for month in MTHS:
        mon=x.loc[x.index.to_period('M')==pd.Period(month)]
        if len(mon)==0:raise ValueError('empty month')
        for model in ALL_MODELS:
            S=sigmas[month][model]
            target=gmvp_weights(S,cap=0.15) # frozen original optimizer: NO fallback
            if abs(target.sum()-1)>1e-7 or target.max()>0.1500001 or target.min()< -1e-8:
                raise ValueError(f'GMVP CONSTRAINT FAIL {month} {model}')
            turn=one_way_turnover(target,prev[model])
            cost10=2*turn*10/10000
            cur=target.copy()
            for i,(day,asset_r) in enumerate(mon.iterrows()):
                r=asset_r.to_numpy(float)
                predvar=float(cur@S@cur)
                gross,after=drift_after_return(cur,r)
                if predvar<=0 or not np.isfinite(predvar):raise ValueError('Invalid GMVP predicted variance')
                daily.append({'date':str(day.date()),'period':month,'method':model,
                   'gross_return':gross,'predicted_daily_variance':predvar,
                   'trading_cost_base':cost10 if i==0 else 0.0})
                cur=after
            prev[model]=cur
            monthly.append({'period':month,'method':model,'n_days':len(mon),'asset_cap':0.15,
                'turnover_half_l1':turn,'trade_cost_10bps':cost10,
                'min_weight_posttrade':float(target.min()),'max_weight_posttrade':float(target.max()),
                'forecast_daily_vol_posttrade':float(np.sqrt(target@S@target)),
                'min_weight_month_end_drift':float(cur.min()),'max_weight_month_end_drift':float(cur.max())})
            for j,w in enumerate(target):
                weights.append({'period':month,'method':model,'portfolio_order':j,'portfolio_id':EXPECTED_FF25_COLUMNS[j],
                                'target_weight':float(w)})
    D=pd.DataFrame(daily);M=pd.DataFrame(monthly);W=pd.DataFrame(weights)
    if len(D)!=14*2011 or len(M)!=14*96 or len(W)!=14*96*25:raise ValueError('GMVP missing portfolios')
    summ=pd.concat([total_return_stats(D,M,cost_bps=v,ann_days=252) for v in (0.,10.,25.)],ignore_index=True)
    return D,M,W,summ


def compare_originals(full:pd.DataFrame,root:Path) ->pd.DataFrame:
    orig=pd.read_csv(root/'outputs/tables/stage3_monthly_oos.csv')
    # original schema inspected at runtime in tests/audit
    if 'period' in orig.columns:orig=orig.rename(columns={'period':'month'})
    out=[]
    for m in COMPARATORS:
        a=full.loc[full.model.eq(m),['month','loss_sum']].sort_values('month')
        b=orig.loc[orig.method.eq(m),['month','loss_sum']].sort_values('month')
        if len(b)!=96 or len(a)!=96:raise ValueError(f'frozen original comparator length {m}')
        if a.month.tolist()!=b.month.tolist():raise ValueError('Original month ordering mismatched')
        delta=a.loss_sum.to_numpy()-b.loss_sum.to_numpy()
        out.append({'model':m,'n_months':len(a),'max_monthly_loss_abs_difference':float(np.abs(delta).max()),
                    'recomputed_full_day_loss_mean':float(a.loss_sum.sum()/2011),
                    'original_full_day_loss_mean':float(b.loss_sum.sum()/2011)})
    return pd.DataFrame(out)


def run(root:Path,external_zip:Path,out:Path,*,gmvp:bool=True):
    cfg=json.loads((root/'configs/nonlinear/RISK_SCORE_PROTOCOL_LOCK.json').read_text())
    if cfg['protocol_id']!='RISK-LOCKED-BEFORE-SCORING':raise ValueError('Missing pre-score lock')
    if sha(external_zip)!=cfg['source_sha256']['FF25_raw']:raise ValueError('Wrong FF25 input')
    if not (out/'RISK_SYNTHETIC_PREFLIGHT.json').exists():raise ValueError('Synthetic preflight not executed')
    pre=json.loads((out/'RISK_SYNTHETIC_PREFLIGHT.json').read_text())
    if pre['status']!='PASS_SYNTHETIC_PRE_SCORE' or pre['protocol_sha256']!=sha(root/'configs/nonlinear/RISK_SCORE_PROTOCOL_LOCK.json'):
        raise ValueError('Synthetic preflight/protocol mismatch')
    verify_lock(root,cfg,external_zip)  # frozen FORECAST matrices/panel/CSV are read-only
    x=source_returns(external_zip)
    sigmas=covariance_by_month(root)
    out.mkdir(parents=True,exist_ok=True)
    merged,m_month,m_summary=marginal_scores(root,cfg['floor'])
    merged.to_csv(out/'RISK_MARGINAL_PER_PORTFOLIO.csv',index=False,float_format='%.17g')
    m_month.to_csv(out/'RISK_MARGINAL_MONTHLY.csv',index=False,float_format='%.17g')
    m_summary.to_csv(out/'RISK_MARGINAL_MODEL_COMPARISON.csv',index=False,float_format='%.17g')
    print('RISK marginal score construction completed',flush=True)
    full,fixed,f_month,f_sum,year=full_covariance_scores(x,sigmas)
    full.to_csv(out/'RISK_25D_GAUSSIAN_DAILY.csv',index=False,float_format='%.17g')
    f_month.to_csv(out/'RISK_25D_GAUSSIAN_MONTHLY.csv',index=False,float_format='%.17g')
    f_sum.to_csv(out/'RISK_25D_MODEL_COMPARISON.csv',index=False,float_format='%.17g')
    year.to_csv(out/'RISK_25D_YEARLY.csv',index=False,float_format='%.17g')
    fixed.to_csv(out/'RISK_FIXED_EW_DAILY.csv',index=False,float_format='%.17g')
    fixed.groupby('model',sort=False).agg(mean_daily_ew_qlike=('equalweight_qlike','mean'),
      mean_variance_squared_error=('equalweight_variance_sq_error','mean'),days=('date','size')).reset_index().to_csv(
      out/'RISK_FIXED_EW_MODEL_COMPARISON.csv',index=False,float_format='%.17g')
    c=compare_originals(f_month,root)
    c.to_csv(out/'RISK_FROZEN_COMPARATOR_RECONCILIATION.csv',index=False,float_format='%.17g')
    if c.max_monthly_loss_abs_difference.max()>1e-7:raise ValueError('Original scores do not reconcile')
    print('RISK Gaussian 25D and fixed EW scoring completed; original comparators reconciled',flush=True)
    if gmvp:
      gd,gm,gw,gs=economic_outcomes(x,sigmas)
      gd.to_csv(out/'RISK_GMVP_DAILY.csv',index=False,float_format='%.17g')
      gm.to_csv(out/'RISK_GMVP_MONTHLY.csv',index=False,float_format='%.17g')
      gw.to_csv(out/'RISK_GMVP_REBALANCE_WEIGHTS.csv',index=False,float_format='%.17g')
      gs.to_csv(out/'RISK_GMVP_COST_SENSITIVITY.csv',index=False,float_format='%.17g')
      print('RISK GMVP and hypothetical 0/10/25bps cost evaluation completed',flush=True)
    else:
      gs=pd.DataFrame()
    q={'status':'RISK_SCORE_CONSTRUCTION_PASS','n_days':len(x),'n_months':len(MTHS),'methods_marginal':len(MODELS),
       'methods_full':len(ALL_MODELS),'marginal_rows':len(merged),'full_daily_rows':len(full),
       'gmvp_daily_rows':0 if gs.empty else len(gd),
       'original_comparator_max_abs_monthly_delta':float(c.max_monthly_loss_abs_difference.max()),
       'source_sha256':sha(external_zip),'protocol_sha256':sha(root/'configs/nonlinear/RISK_SCORE_PROTOCOL_LOCK.json'),
       'retrospective_exploratory':True,'2026_outcomes_evaluated':False}
    (out/'RISK_SCORE_SUMMARY.json').write_text(json.dumps(q,indent=2)+'\n')
    return q


def main():
    p=argparse.ArgumentParser();p.add_argument('--zip',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('outputs/nonlinear/risk_evaluation'))
    p.add_argument('--no-gmvp',action='store_true')
    a=p.parse_args()
    print(json.dumps(run(Path.cwd(),a.zip,a.out,gmvp=not a.no_gmvp),indent=2),flush=True)
if __name__=='__main__':main()
