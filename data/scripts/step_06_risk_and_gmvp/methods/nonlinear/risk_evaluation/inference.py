"""Exploratory RISK paired month-block intervals, mandatory flagged-month attribution.

No model refitting, no confirmatory inference; sample was previously inspected.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from src.eval.stage4_inference import circular_block_indices

MONTHS=pd.period_range('2018-01','2025-12',freq='M').astype(str).tolist()


def _monthly_pivot(df:pd.DataFrame,month_col:str,value_col:str):
    if df.duplicated(['model',month_col]).any():raise ValueError('Duplicate grouped metric')
    p=df.pivot(index=month_col,columns='model',values=value_col).loc[MONTHS]
    if p.isna().any().any():raise ValueError('Unmatched month group')
    return p


def _ci(vals):return np.quantile(vals,[0.025,0.975])


def inference(root:Path,out:Path,*,draws:int=5000,seed:int=20261109)->pd.DataFrame:
    cfg=json.loads((root/'configs/nonlinear/RISK_SCORE_PROTOCOL_LOCK.json').read_text())
    if draws!=cfg['bootstrap']['draws'] or seed!=cfg['bootstrap']['seed']:raise ValueError('Bootstrap is locked')
    marginal=pd.read_csv(out/'RISK_MARGINAL_MONTHLY.csv')
    full=pd.read_csv(out/'RISK_25D_GAUSSIAN_MONTHLY.csv')
    daily=pd.read_csv(out/'RISK_GMVP_DAILY.csv')
    pq=_monthly_pivot(marginal,'target_month','qlike')
    ps=_monthly_pivot(full,'month','loss_sum')
    pn=_monthly_pivot(full,'month','n_days')
    if not (pn.nunique(axis=1)==1).all():raise ValueError('Different daily observations')
    ndays=pn.iloc[:,0].to_numpy(int)
    if ndays.sum()!=2011:raise ValueError('Unmatched 25D daily count')
    diffs=[('marginal_qlike','XGB-A','Ridge_FullA'),('marginal_qlike','XGB-B','XGB-A'),
           ('marginal_qlike','RF-B','RF-A'),('marginal_qlike','HistGB-B','HistGB-A'),
           ('marginal_qlike','XGB-A','EWMA40'),('full25_daily_gaussian','XGB-A','LedoitWolf-250'),
           ('full25_daily_gaussian','XGB-A','LH1500-EWMA40'),('full25_daily_gaussian','XGB-B','XGB-A'),
           ('gmvp_realized_vol_pp','XGB-A','LedoitWolf-250')]
    # per-model-month sum, sumsq, count of realized gross portfolio returns,
    # conditional on decisions already made, no resampled model refit/rebalance.
    gross=daily.groupby(['method','period'],sort=True).gross_return.agg(['sum','size',lambda x:float(np.square(x.to_numpy()).sum())]).reset_index()
    gross.columns=['model','month','sum_gross','n_days','sum_gross_sq']
    portfolio_sums={field:_monthly_pivot(gross,'month',field) for field in ['sum_gross','sum_gross_sq','n_days']}
    rows=[]
    block_draws={block:circular_block_indices(96,block,draws,np.random.default_rng(seed+block))
                 for block in (3,6,12)}
    for family,a,b in diffs:
      if family=='marginal_qlike':
          d=(pq[a]-pq[b]).to_numpy(float);obs=float(d.mean())
      elif family=='full25_daily_gaussian':
          d=(ps[a]-ps[b]).to_numpy(float);obs=float(d.sum()/ndays.sum())
      else:
          d=None
          sg=portfolio_sums['sum_gross'];ss=portfolio_sums['sum_gross_sq'];n=portfolio_sums['n_days']
          if not ((n[a]==n[b]).all() and (n[a].to_numpy()==ndays).all()):
              raise ValueError('Unmatched GMVP days')
          count=float(ndays.sum())
          def vol(sumr,sumr2,nn):
              return np.sqrt(252*np.maximum((sumr2-sumr*sumr/nn)/(nn-1),0))
          obs=float(100*(vol(sg[a].sum(),ss[a].sum(),count)-vol(sg[b].sum(),ss[b].sum(),count)))
      for block,indices in block_draws.items():
          if family=='marginal_qlike':
              res=d[indices].mean(axis=1)
          elif family=='full25_daily_gaussian':
              res=d[indices].sum(axis=1)/ndays[indices].sum(axis=1)
          else:
              cnt=ndays[indices].sum(axis=1)
              s1=sg[a].to_numpy()[indices].sum(axis=1); s2=sg[b].to_numpy()[indices].sum(axis=1)
              q1=ss[a].to_numpy()[indices].sum(axis=1); q2=ss[b].to_numpy()[indices].sum(axis=1)
              res=100*(vol(s1,q1,cnt)-vol(s2,q2,cnt))
          lo,hi=_ci(res)
          rows.append({'contrast_family':family,'model':a,'benchmark':b,'observed_model_minus_benchmark':obs,
                       'ci95_lower':float(lo),'ci95_upper':float(hi),'block_months':block,'n_draws':draws,
                       'seed':seed+block,'interval':'exploratory paired circular month-block percentile',
                       'n_months':96,'n_days':2011,'zero_in_interval':bool(lo<=0<=hi),
                       'conditional_path_only':True,'multiple_comparison_adjusted':False})
    result=pd.DataFrame(rows)
    if len(result)!=27:raise ValueError('Predeclared contrast count')
    result.to_csv(out/'RISK_EXPLORATORY_PAIRED_BOOTSTRAP.csv',index=False,float_format='%.17g')
    return result


def flagged_attribution(root:Path,out:Path)->dict:
    cfg=json.loads((root/'configs/nonlinear/RISK_SCORE_PROTOCOL_LOCK.json').read_text())
    marginal=pd.read_csv(out/'RISK_MARGINAL_MONTHLY.csv')
    full=pd.read_csv(out/'RISK_25D_GAUSSIAN_MONTHLY.csv')
    rows=[]
    contrasts=[('Ridge_FullA','HAR_Ridge','2020-06'),('Ridge_FullA','EWMA40','2020-06'),
       ('XGB-A','XGB-B','2023-04'),('XGB-A','EWMA40','2023-04'),
       ('XGB-A','LedoitWolf-250','2023-04'),('Ridge_FullA','LedoitWolf-250','2020-06')]
    for model,bench,month in contrasts:
      for family,df,mcol,vcol in [('marginal_qlike',marginal,'target_month','qlike'),
                                 ('25d_gaussian_loss_sum',full,'month','loss_sum')]:
        if family=='marginal_qlike' and bench=='LedoitWolf-250':continue
        if family=='25d_gaussian_loss_sum' and bench in ('HAR_Ridge','EWMA40','XGB-B'):
            # These are valid 25D hybrids, retain both for detailed attribution.
            pass
        p=_monthly_pivot(df,mcol,vcol)
        x=p[model]-p[bench]
        flagged=float(x.loc[month]);total=float(x.sum())
        sensitivity=float(x.drop(index=month).sum()/((2011- (22 if month=='2020-06' else 19)) if family=='25d_gaussian_loss_sum' else 95))
        rows.append({'metric':family,'model':model,'benchmark':bench,'flagged_month':month,
                     'flagged_month_signed_delta':flagged,'full_96month_signed_total_delta':total,
                     'signed_share_of_net_delta':float(flagged/total) if abs(total)>1e-10 else np.nan,
                     'posthoc_exclude_flagged_month_diff':sensitivity,
                     'sensitivity_units':'mean daily loss' if family=='25d_gaussian_loss_sum' else 'mean monthly QLIKE',
                     'posthoc_not_primary':True})
    d=pd.DataFrame(rows)
    d.to_csv(out/'RISK_FLAGGED_MONTH_ATTRIBUTION.csv',index=False,float_format='%.17g')
    marginal_rows=pd.read_csv(out/'RISK_MARGINAL_PER_PORTFOLIO.csv')
    alerts=marginal_rows[marginal_rows.was_clipped].copy()
    if len(alerts)!=7:raise ValueError('Seven floor events missing')
    alerts['qlike_reconstruction']=np.log(1e-10)+alerts.target_variance/1e-10
    if not np.allclose(alerts.qlike,alerts.qlike_reconstruction,rtol=1e-12):
        raise ValueError('Clipped QLIKE not reconciled')
    alerts[['model','target_month','portfolio_id','portfolio_order','prediction_variance_raw',
            'prediction_variance','target_variance','qlike','was_clipped']].to_csv(
            out/'RISK_FLAGGED_PORTFOLIO_CONTRIBUTIONS.csv',index=False,float_format='%.17g')
    summary={'flagged_events':len(alerts),'months':['2020-06','2023-04'],
             'max_portfolio_qlike':float(alerts.qlike.max()),
             'min_portfolio_qlike':float(alerts.qlike.min()),
             'full_sample_flagged_retained':True,'posthoc_sensitivity_only':True}
    (out/'RISK_FLAGGED_MONTH_SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary

if __name__=='__main__':
    root=Path.cwd();out=root/'outputs/nonlinear/risk_evaluation'
    print(inference(root,out).to_string(index=False))
    print(flagged_attribution(root,out))
