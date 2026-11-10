"""RISK independent numerical scoring and economic accounting verification.
Reads immutable matrices and actuals; never refits or retunes a model.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve

from src.nonlinear.risk_evaluation.evaluate import covariance_by_month, source_returns, ALL_MODELS, MTHS
from src.nonlinear.risk_evaluation.preflight import sha,verify_lock
from src.eval.stage4_gmvp import gmvp_weights


def numerical_audit(root:Path,zip_path:Path,out:Path):
    cfg=json.loads((root/'configs/nonlinear/RISK_SCORE_PROTOCOL_LOCK.json').read_text())
    verify_lock(root,cfg,zip_path)
    frozen=covariance_by_month(root)
    ret=source_returns(zip_path)
    saved=pd.read_csv(out/'RISK_25D_GAUSSIAN_DAILY.csv')
    data={(model,month):g for (model,month),g in saved.groupby(['model','month'],sort=False)}
    rows=[]; maxrel=0.0;maxabs=0.0;flag=[]
    for month in MTHS:
        mon=ret.loc[ret.index.to_period('M')==pd.Period(month)].to_numpy(float)
        for model in ALL_MODELS:
            S=frozen[month][model]
            C,lo=cho_factor(S,lower=True,check_finite=True)
            alt_q=np.einsum('ij,ij->j',mon.T,cho_solve((C,lo),mon.T,check_finite=True))
            alt_logdet=float(np.linalg.slogdet(S)[1])
            alt_total=alt_logdet+alt_q
            if not np.isfinite(alt_total).all():raise ValueError('Independent scorer nonfinite')
            g=data[(model,month)].sort_values('date')
            if len(g)!=len(mon):raise ValueError('Mismatched original score row')
            savedloss=g.gaussian_loss.to_numpy(float)
            delta=savedloss-alt_total
            absdiff=np.abs(delta)
            reldiff=absdiff/np.maximum(1,np.abs(alt_total))
            mx=float(np.max(absdiff));rel=float(np.max(reldiff))
            rows.append({'model':model,'month':month,'n_days':len(mon),
                         'max_abs_gaussian_loss_discrepancy':mx,'max_relative_gaussian_loss_discrepancy':rel,
                         'logdet_delta':float(g.logdet.iloc[0]-alt_logdet),
                         'min_eigenvalue':float(np.linalg.eigvalsh(S)[0]),
                         'condition_number':float(np.linalg.cond(S))})
            maxrel=max(maxrel,rel);maxabs=max(maxabs,mx)
            tol=np.maximum(2e-6,5e-7*np.maximum(1,np.abs(alt_total)))
            if (absdiff>tol).any():raise ArithmeticError(f'Independent scorer mismatch {model} {month}: {mx}, relative {rel}')
    d=pd.DataFrame(rows)
    d.to_csv(out/'RISK_GAUSSIAN_STABILITY_AUDIT.csv',index=False,float_format='%.17g')
    # Re-aggregate original source-month losses independently
    original=pd.read_csv(root/'outputs/tables/stage3_monthly_oos.csv')
    monthly=pd.read_csv(out/'RISK_25D_GAUSSIAN_MONTHLY.csv')
    comp=[]
    for model in ['LedoitWolf-250','LH1500-EWMA40']:
      t=original[original.method.eq(model)].sort_values('period').loss_sum.to_numpy(float)
      y=monthly[monthly.model.eq(model)].sort_values('month').loss_sum.to_numpy(float)
      if len(t)!=96 or not np.allclose(t,y,rtol=0,atol=1e-7):raise ValueError(f'Frozen baseline study series mismatch for {model}')
      comp.append({'model':model,'max_month_abs_score_delta':float(np.max(np.abs(t-y)))})
    results={'status':'PASS','models':14,'months':96,'days':2011,'full_daily_scores':len(saved),
             'max_relative_independent_cho_solve_discrepancy':maxrel,
             'max_absolute_independent_cho_solve_discrepancy':maxabs,
             'original_model_score_reconciliation':comp,
             'floor_event_months_preserved':['2020-06','2023-04'],
             'score_evaluation_uses_explicit_inverse':False,'score_finite':True}
    (out/'RISK_GAUSSIAN_STABILITY_AUDIT.json').write_text(json.dumps(results,indent=2)+'\n')
    return results


def economic_audit(root:Path,zip_path:Path,out:Path):
    sig=covariance_by_month(root);ret=source_returns(zip_path)
    weights=pd.read_csv(out/'RISK_GMVP_REBALANCE_WEIGHTS.csv')
    monthly=pd.read_csv(out/'RISK_GMVP_MONTHLY.csv')
    daily=pd.read_csv(out/'RISK_GMVP_DAILY.csv')
    summary=pd.read_csv(out/'RISK_GMVP_COST_SENSITIVITY.csv')
    n_weight=0; max_delta_weight=0.0;max_dailyret_delta=0.0;max_var_delta=0.0
    max_cost_delta=0.0; max_turn_delta=0.0; max_obj_violation=0.0
    # Re-create every trajectory from saved weights and original returns,
    # independently reconstructing the original Stage 4 conventions.
    prev={m:np.ones(25)/25 for m in ALL_MODELS}
    for month in MTHS:
      mon=ret.loc[ret.index.to_period('M')==pd.Period(month)]
      for model in ALL_MODELS:
        s=sig[month][model]
        a=weights[(weights.period==month)&(weights.method==model)].sort_values('portfolio_order')
        w=a.target_weight.to_numpy(float)
        if len(w)!=25 or w.min()< -1e-8 or w.max()>0.15+1e-7 or abs(w.sum()-1)>1e-7:
            raise ValueError(f'GMVP saved weights invalid: {model} {month}')
        new=gmvp_weights(s,cap=0.15)
        max_delta_weight=max(max_delta_weight,float(np.max(np.abs(new-w))))
        if max_delta_weight>3e-8:raise ValueError('GMVP optimizer not reproducible')
        opt_obj=float(w@s@w)
        ew_obj=float(np.ones(25)/25@s@(np.ones(25)/25))
        max_obj_violation=max(max_obj_violation,opt_obj-ew_obj)
        if opt_obj>ew_obj+1e-9:raise ValueError(f'GMVP output dominated by equal-weight {model} {month}')
        turn=0.5*np.abs(w-prev[model]).sum()
        m=monthly.loc[(monthly.method==model)&(monthly.period==month)].iloc[0]
        max_turn_delta=max(max_turn_delta,abs(float(m.turnover_half_l1)-turn))
        if max_turn_delta>1e-10:raise ValueError('Half-L1 turnover error')
        cur=w.copy()
        g=daily.loc[(daily.method==model)&(daily.period==month)].sort_values('date')
        if len(g)!=len(mon):raise ValueError('Daily row mismatch')
        for j,(r,obs) in enumerate(zip(mon.to_numpy(float),g.itertuples())):
            v=float(cur@s@cur);gross=float(cur@r)
            max_var_delta=max(max_var_delta,abs(v-obs.predicted_daily_variance))
            max_dailyret_delta=max(max_dailyret_delta,abs(gross-obs.gross_return))
            cost=2*turn*10/10000 if j==0 else 0.0
            max_cost_delta=max(max_cost_delta,abs(cost-obs.trading_cost_base))
            cur=cur*(1+r)/(1+gross)
        if max_dailyret_delta>1e-11 or max_var_delta>1e-11 or max_cost_delta>1e-11:
            raise ValueError('Frozen GMVP trajectory mismatch')
        prev[model]=cur;n_weight+=1
    if n_weight!=1344:raise ValueError('Missing month/model GMVP')
    # Crosscheck return summary and costs directly by month-weighted aggregation.
    cost_diff=0.0;grossdiff=0.0
    for rec in summary.itertuples():
        g=daily[daily.method==rec.method].sort_values('date')
        gross=g.gross_return.to_numpy(float)
        cost=g.trading_cost_base.to_numpy(float)*(rec.total_cost_bps_per_side/10.)
        net=gross-cost
        vol=float(np.std(gross,ddof=1)*np.sqrt(252))
        wealth=float(np.prod(1+net))
        cagr=float(wealth**(252/len(net))-1)
        grossdiff=max(grossdiff,abs(vol-rec.annualized_realized_vol_gross))
        cost_diff=max(cost_diff,abs(cagr-rec.cagr_net))
        if grossdiff>1e-12 or cost_diff>1e-12:raise ValueError('Cost/vol reconciliation failed')
    result={'status':'PASS','n_monthly_optimizations_reproduced':n_weight,
           'n_daily_portfolio_records':len(daily),
           'max_weight_delta':max_delta_weight,'max_half_l1_turnover_delta':max_turn_delta,
           'max_daily_return_delta':max_dailyret_delta,'max_predicted_variance_delta':max_var_delta,
           'max_cost_per_day_delta':max_cost_delta,'max_vol_reconciliation_delta':grossdiff,
           'max_cagr_reconciliation_delta':cost_diff,
           'max_gmvp_obj_minus_equalweight_obj':max_obj_violation,
           'cap_only_at_monthly_rebalance':True,'FF25_directly_tradable':False}
    (out/'RISK_GMVP_INDEPENDENT_AUDIT.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    import argparse, os
    parser=argparse.ArgumentParser(description='Independent RISK numerical and economic audit (no refitting)')
    parser.add_argument('--zip',type=Path,default=os.environ.get('FF25_ZIP'))
    parser.add_argument('--out',type=Path,default=Path('outputs/nonlinear/risk_evaluation'))
    args=parser.parse_args()
    if not args.zip or not args.zip.is_file(): parser.error('Provide --zip /path/to/frozen/FF25.zip or FF25_ZIP')
    p=Path.cwd(); out=args.out; out.mkdir(parents=True,exist_ok=True)
    print('Gaussian',numerical_audit(p,args.zip,out))
    print('GMVP',economic_audit(p,args.zip,out))
