"""EXPLAIN: locked reconstruction, pre-floor SHAP and failure-case attribution.

NO new candidate training or model tuning. RISK scores remain immutable.
Run: OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m src.nonlinear.explainability.explain --out outputs/nonlinear/explainability
"""
from __future__ import annotations
import argparse, hashlib, json, platform, time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import shap
import sklearn
import xgboost as xgb
from scipy.linalg import solve_triangular
from src.nonlinear.forecasting.construct import read_completed_training_labels, read_features_only
from src.nonlinear.tree_models.models import learner
from src.nonlinear.linear_models.baselines import build_regressor
from src.nonlinear.risk_evaluation.evaluate import source_returns

FLOOR=1e-10
FAMILIES=('RF','HistGB','XGB')
LOCKED_CASES={('Ridge_FullA','2020-06'):3,('XGB-A','2023-04'):4}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def check_freeze(root:Path, lock:dict, raw_zip:Path, release_curation:bool=False, public_rebuild:bool=False):
    if public_rebuild:
        from public_release.pre_explainability_freeze import check
        return check(root,raw_zip)
    if release_curation:
        raise ValueError('Retired release-curation mode; use --public-rebuild for source-based reproducibility')
    # Original EXPLAIN strict archive mode: leave byte-exact historic gate unchanged.
    assert sha(raw_zip)==lock['inputs']['official_ff25_zip_sha256']
    for rel,h in lock['inputs'].items():
        if rel!='official_ff25_zip_sha256' and sha(root/rel)!=h:raise ValueError(f'Input mutated {rel}')
    data=json.loads((root/'outputs/nonlinear/explainability/EXPLAIN_RISK_FROZEN_ENTRY_HASHES.json').read_text())
    if data['baseline_file_count']!=442:raise ValueError('Wrong frozen file count')
    for rel,h in data['entries'].items():
        if sha(root/rel)!=h:raise ValueError(f'FROZEN RISK MODIFIED: {rel}')


def explain_tree(model,family:str,x:np.ndarray,bg:np.ndarray,cols:list[str],tolerance:float):
    raw=np.asarray(model.predict(x),float)
    if family=='XGB':
        # True TreeSHAP in xgboost; tree-cover baseline is derived from the
        # historically eligible fit set, not from the evaluation period.
        s=np.asarray(model.get_booster().predict(xgb.DMatrix(x),pred_contribs=True,approx_contribs=False),float)
        contribution=s[:,:-1];base=s[:,-1]
        method='XGBoost native exact TreeSHAP (historical training-path cover)'
    else:
        e=shap.TreeExplainer(model,data=bg,model_output='raw',feature_perturbation='interventional')
        contribution=np.asarray(e.shap_values(x),float)
        ev=np.asarray(e.expected_value,float).reshape(-1)
        if len(ev)!=1:raise ValueError('Unexpected multioutput SHAP')
        base=np.full(len(x),float(ev[0]));method='TreeSHAP interventional (32 historical training background rows)'
    assert contribution.shape==(len(x),len(cols))
    error=contribution.sum(axis=1)+base-raw
    # XGBoost internally sums float32 leaf contributions. The originally locked
    # 1e-10 absolute check can fail on correct native exact TreeSHAP because
    # float32 summation rounding exceeds that strict threshold. Preserve a
    # separately reported failure of that original check, and use an explicit
    # floating-point backward-error bound, never a test-outcome-specific choice.
    if family=='XGB':
        roundoff_bound=32*np.finfo(np.float32).eps * (np.sum(np.abs(contribution),axis=1)+np.abs(base))
        allowed=np.maximum(tolerance,roundoff_bound)
    else:
        allowed=np.full(len(raw),tolerance)
    if not np.isfinite(contribution).all() or np.any(np.abs(error)>allowed):
        raise ValueError(f'{family} SHAP additivity exceeded machine bound: {np.max(abs(error))}, {np.max(allowed)}')
    return contribution,base,raw,error,method


def checked_case_matrix_components(root:Path, rawzip:Path):
    # A limited preselected two-event case study. Never modifies RISK full result.
    rr=source_returns(rawzip)
    f=root/'outputs/nonlinear/forecasts'
    cov=np.load(f/'FORECAST_COVARIANCE_MATRICES_2018_2025.npy')
    meta=pd.read_csv(f/'FORECAST_COVARIANCE_MATRICES_METADATA.csv')
    comp=np.load(f/'FORECAST_FROZEN_ORIGINAL_COMPARATORS.npy')
    cmeta=pd.read_csv(f/'FORECAST_FROZEN_ORIGINAL_COMPARATORS_METADATA.csv')
    frozen_monthly=pd.read_csv(root/'outputs/nonlinear/risk_evaluation/RISK_25D_GAUSSIAN_MONTHLY.csv')
    out=[];modes=[]
    cases=[('Ridge_FullA','2020-06'),('XGB-A','2023-04')]
    for main,month in cases:
        for model in dict.fromkeys([main, 'XGB-B' if month=='2023-04' else 'HAR_Ridge', 'LedoitWolf-250','LH1500-EWMA40']):
            if model in ('LedoitWolf-250','LH1500-EWMA40'):
                ix=cmeta.index[(cmeta.model==model)&(cmeta.target_month==month)].tolist();mat=comp[ix[0]]
            else:
                ix=meta.index[(meta.model==model)&(meta.target_month==month)].tolist();mat=cov[ix[0]]
            assert len(ix)==1
            r=rr.loc[rr.index.to_period('M')==pd.Period(month)].to_numpy(float)
            L=np.linalg.cholesky(mat)
            logdet=2*np.log(np.diag(L)).sum()
            w=solve_triangular(L,r.T,lower=True,check_finite=True)
            q=float((w*w).sum()); logdet_sum=float(len(r)*logdet)
            # Nonnegative orthogonal spectral energy terms. Sign/rotation of
            # eigenvectors is irrelevant because contributions are squared.
            eig,evec=np.linalg.eigh(mat)
            proj=r@evec
            contributions=np.square(proj).sum(axis=0)/eig
            if not np.isclose(q,contributions.sum(),rtol=1e-8,atol=1e-5):
                raise ValueError('Spectral precision decomposition disagrees with Cholesky')
            for idx in np.argsort(contributions)[::-1]:
                modes.append({'model':model,'month':month,'eigenmode_ascending_index':int(idx),
                              'eigenvalue':float(eig[idx]),'precision_weighted_quadratic_contribution':float(contributions[idx]),
                              'share_of_quadratic':float(contributions[idx]/q)})
            record=frozen_monthly.loc[(frozen_monthly.month==month)&(frozen_monthly.model==model)]
            assert len(record)==1,(model,month)
            old=record.iloc[0]
            err=max(abs(float(old.logdet_sum)-logdet_sum),abs(float(old.quadratic_sum)-q),
                    abs(float(old.loss_sum)-(logdet_sum+q)))
            if err>max(1e-4,1e-9*abs(float(old.loss_sum))):
                raise ValueError(f'Frozen RISK Gaussian reconciliation failed {model} {month}, err={err}')
            out.append({'model':model,'month':month,'n_days':len(r),'logdet_sum':logdet_sum,
                        'quadratic_sum':q,'gaussian_loss_sum':logdet_sum+q,'frozen_score_abs_error':err,
                        'min_eigenvalue':float(eig.min()),'condition_number':float(eig.max()/eig.min()),
                        'smallest_eigenvalue_precision_share':float(contributions[0]/q),
                        'largest_single_mode_share':float(contributions.max()/q)})
    return pd.DataFrame(out),pd.DataFrame(modes)


def build(root:Path,rawzip:Path,out:Path, years:list[int] | None=None, release_curation:bool=False, public_rebuild:bool=False):
    start=time.time();out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((root/'configs/nonlinear/EXPLAIN_PROTOCOL_LOCK.json').read_text())
    check_freeze(root,cfg,rawzip,release_curation=release_curation, public_rebuild=public_rebuild)
    tree_models=json.loads((root/'configs/nonlinear/TREE_MODEL_PROTOCOL.json').read_text())
    forecasting=json.loads((root/'configs/nonlinear/FORECAST_PROTOCOL_LOCK.json').read_text())
    a=forecasting['feature_A'];b=forecasting['feature_B_extra']
    panel=root/'outputs/nonlinear/tables/FEATURE_ML_PANEL.csv'
    future=read_features_only(panel,a,b)
    pred=pd.read_csv(root/'outputs/nonlinear/forecasts/FORECAST_MARGINAL_FORECASTS_2018_2025.csv')
    if len(pred)!=28800 or pred.target_month.max()!='2025-12':raise ValueError('FORECAST future quarantine compromised')
    frozen=pred.set_index(['model','target_month','portfolio_order']).sort_index()
    rows=[];globalrows=[];bgrows=[];regrows=[];casefeat=[];recon=[];cutoff=[];sensitivity=[];methodaudit=[]
    sample_months={f'{y}-{m:02d}' for y in range(2018,2026) for m in (1,4,7,10)}|{'2020-06'}
    shap_tolerance=float(cfg['interpretability']['additivity_abs_tolerance'])
    for year in (years if years is not None else cfg['years']):
        train=read_completed_training_labels(panel,year,a,b)
        test=future[future.target_month.str.startswith(str(year))].copy().sort_values(['target_month','portfolio_order'])
        if len(test)!=300 or train.target_month.max()!=f'{year-1}-12':raise ValueError('Annual refit contaminated')
        cutoff.append({'refit_year':year,'train_first_target':'2000-01','train_last_target':train.target_month.max(),
                       'max_training_label_available_at':train.label_available_at.max(),
                       'n_training_months':int(train.target_month.nunique()),'n_training_rows':len(train),
                       'n_predictable_rows':len(test)})
        for mid in cfg['models']:
            family=mid.split('-')[0] if '-' in mid else 'Ridge'
            fs=mid[-1] if family!='Ridge' else 'A'
            cols=a+(b if fs=='B' else [])
            if family=='Ridge':
                model=build_regressor('Ridge_FullA',forecasting['ridge_alpha']['Ridge_FullA']);cols=a
            else:
                model=learner(tree_models,family,forecasting['TREE_selected_A_hyperparameters'][family])
            xtr=train[cols].to_numpy(float);xt=test[cols].to_numpy(float); ytr=train.target_variance.to_numpy(float)
            model.fit(xtr,ytr)
            print(f'EXPLAIN TIME fit {year} {mid} +{time.time()-start:.1f}s', flush=True)
            raw=np.asarray(model.predict(xt),float)
            # Compare every raw prediction—not just clipping after post-processing.
            ix=pd.MultiIndex.from_arrays([np.repeat(mid,len(test)),test.target_month,test.portfolio_order],names=frozen.index.names)
            prior=frozen.loc[ix]
            ref=prior.prediction_variance_raw.to_numpy(float)
            error=np.abs(raw-ref)
            if np.max(error)>cfg['prediction_check']['max_absolute_error'] or np.any(~np.isfinite(raw)):
                raise ValueError(f'{mid} {year}: FORECAST raw forecasts not reproducible; {np.max(error)}')
            clipped=np.maximum(raw,FLOOR)
            if not np.allclose(clipped,prior.prediction_variance.to_numpy(float),atol=5e-12,rtol=1e-10):
                raise ValueError(f'FORECAST clipped mismatch {mid} {year}')
            recon.append({'model':mid,'year':year,'max_abs_raw_error':float(error.max()),
                          'mean_abs_raw_error':float(error.mean()),'n_rows':len(test),
                          'n_clipped':int((raw<FLOOR).sum()),'forecasting_raw_sha256':sha(root/'outputs/nonlinear/forecasts/FORECAST_MARGINAL_FORECASTS_2018_2025.csv')})
            print(f'EXPLAIN refit {year} {mid} VERIFIED raw forecast max err={error.max():.3g}',flush=True)
            if family=='Ridge':
                scaler=model.named_steps['scale'];lm=model.named_steps['model']
                case=test[test.target_month.eq('2020-06')] if year==2020 else test.iloc[0:0]
                if len(case):
                    cx=case[cols].to_numpy(float)
                    z=scaler.transform(cx);contr=z*lm.coef_[None,:]
                    intercept=float(lm.intercept_)
                    assert np.max(np.abs(contr.sum(axis=1)+intercept-model.predict(cx)))<1e-12
                    for i,r in enumerate(case.itertuples()):
                        if float(model.predict(cx)[i])>=FLOOR:continue
                        for j,c in enumerate(cols):
                            regrows.append({'year':year,'month':r.target_month,'portfolio_id':r.portfolio_id,
                                            'portfolio_order':r.portfolio_order,'feature':c,'feature_raw':float(cx[i,j]),
                                            'training_mean':float(scaler.mean_[j]),'training_scale':float(scaler.scale_[j]),
                                            'coefficient_on_standardized_feature':float(lm.coef_[j]),
                                            'standardized_value':float(z[i,j]),'contribution_to_raw_variance':float(contr[i,j]),
                                            'intercept':intercept,'raw_prediction':float(model.predict(cx)[i]),
                                            'prediction_after_floor':float(max(model.predict(cx)[i],FLOOR))})
                continue
            if family=='XGB':
                take=np.ones(len(test),dtype=bool)
            else:
                take=test.target_month.isin(sample_months).to_numpy()
            ex=test.loc[take];xe=ex[cols].to_numpy(float)
            bgindex=np.linspace(0,len(train)-1,32,dtype=int)
            bg=train.iloc[bgindex][cols].to_numpy(float)
            # Fingerprint training-only exact background, no test observation.
            bg_sha=hashlib.sha256(bg.tobytes()).hexdigest()
            bgrows.append({'refit_year':year,'model':mid,'reference':'fitted training-path cover (XGB)' if family=='XGB' else '32 deterministic training feature rows',
                           'background_size':len(train) if family=='XGB' else 32,
                           'background_training_rows':len(train), 'background_max_training_target':train.target_month.max(),
                           'background_feature_sample_sha256':bg_sha})
            if family=='HistGB':
                # Direct TreeSHAP validation failed in the frozen 2022 HistGB-A
                # vintage by 1.759e-6 in raw variance units, not a float32
                # rounding effect. Treat HistGB SHAP as unsupported throughout
                # all years; do not mix SHAP and perturbation importance.
                raw_ex=raw[take]
                historical_median=np.median(train[cols].to_numpy(float),axis=0)
                for j,feature in enumerate(cols):
                    mutated=xe.copy();mutated[:,j]=historical_median[j]
                    delta=raw_ex-np.asarray(model.predict(mutated),float)
                    for i,r in enumerate(ex.itertuples()):
                        sensitivity.append({'model':mid,'year':year,'target_month':r.target_month,
                            'portfolio_id':r.portfolio_id,'portfolio_order':r.portfolio_order,
                            'feature':feature,'feature_value':float(xe[i,j]),
                            'historical_training_median':float(historical_median[j]),
                            'sensitivity_delta_raw_variance':float(delta[i]),
                            'raw_prediction':float(raw_ex[i]),'attribution_type':'ONE_FEATURE_HISTORICAL_MEDIAN_PERTURBATION_NOT_SHAP'})
                methodaudit.append({'model':mid,'year':year,'method':'historical_median_single_feature_perturbation',
                                    'is_shap':False,'max_abs_additivity_error':None,
                                    'reason':'HistGB SHAP 2022 failed strict additivity by 1.759e-6; use consistent non-SHAP sensitivity for all vintages'})
                print(f'EXPLAIN TIME nonSHAP {year} {mid} +{time.time()-start:.1f}s',flush=True)
                continue
            contrib,base,raw_ex,add_err,method=explain_tree(model,family,xe,bg,cols,shap_tolerance)
            print(f'EXPLAIN TIME shap {year} {mid} +{time.time()-start:.1f}s', flush=True)
            if np.max(np.abs(raw_ex-raw[take]))>5e-12:raise ValueError('SHAP sample forecast mismatch')
            methodaudit.append({'model':mid,'year':year,'method':method,'is_shap':True,
                                'max_abs_additivity_error':float(np.max(np.abs(add_err))),'reason':'SHAP in raw pre-floor variance units'})
            for i,r in enumerate(ex.itertuples()):
                for j,c in enumerate(cols):
                    rows.append({'model':mid,'year':year,'target_month':r.target_month,
                                 'portfolio_order':r.portfolio_order,'portfolio_id':r.portfolio_id,
                                 'feature':c,'feature_value':float(xe[i,j]),'raw_prediction':float(raw_ex[i]),
                                 'shap_baseline':float(base[i]),'shap_value':float(contrib[i,j]),
                                 'additivity_error':float(add_err[i]),'passes_original_1e_10_check':bool(abs(add_err[i])<=shap_tolerance), 'was_clipped':bool(raw_ex[i]<FLOOR),
                                 'after_floor_variance':float(max(raw_ex[i],FLOOR)), 'shap_method':method})
            if family=='XGB' and year==2023 and fs in ('A','B'):
                sel=(ex.target_month=='2023-04').to_numpy()
                hist=train[cols].to_numpy(float)
                for ii in np.flatnonzero(sel):
                    rr=ex.iloc[ii]
                    if (rr.portfolio_order not in [12,15,20,21] and fs=='A'):
                        # B case retains all four A flagged indices; filter later.
                        pass
                    for j,c in enumerate(cols):
                        pctl=float(np.mean(hist[:,j]<=xe[ii,j]))
                        casefeat.append({'model':mid,'month':'2023-04','portfolio_id':rr.portfolio_id,
                                         'portfolio_order':int(rr.portfolio_order), 'feature':c,
                                         'value':float(xe[ii,j]),'training_history_percentile':pctl,
                                         'raw_prediction':float(raw_ex[ii]),'floor_flag':bool(raw_ex[ii]<FLOOR)})
    R=pd.DataFrame(recon);A=pd.DataFrame(rows);Bg=pd.DataFrame(bgrows);C=pd.DataFrame(cutoff)
    L=pd.DataFrame(regrows);Xp=pd.DataFrame(casefeat);Sens=pd.DataFrame(sensitivity);Methods=pd.DataFrame(methodaudit)
    if years is not None:
        parts=out/'parts';parts.mkdir(parents=True,exist_ok=True)
        ident=f'{years[0]}_{years[-1]}'
        for name,table in [('recon',R),('shap',A),('background',Bg),('cutoffs',C),('ridge',L),('xgb_case_features',Xp),('histgb_sensitivity',Sens),('methods',Methods)]:
            table.to_csv(parts/f'EXPLAIN_{name}_{ident}.csv',index=False,float_format='%.17g')
        return {'status':'PARTIAL_RECONSTRUCTED','years':years,'n_reconstruction_rows':len(R),'n_raw_forecasts_reconciled':int(R.n_rows.sum()),'n_shap_contributions':len(A)}
    # Full-mode behavior is a fallback for tiny test cases; normal execution uses
    # --years chunks and --aggregate because tool runtimes are constrained.
    return complete_analysis(root,rawzip,out,cfg,pred,panel,R,A,Bg,C,L,Xp,Sens,Methods,start)


def complete_analysis(root:Path,rawzip:Path,out:Path,cfg:dict,pred:pd.DataFrame,panel:Path,
                      R:pd.DataFrame,A:pd.DataFrame,Bg:pd.DataFrame,C:pd.DataFrame,
                      L:pd.DataFrame,Xp:pd.DataFrame,Sens:pd.DataFrame,Methods:pd.DataFrame,start:float):
    if len(R)!=56 or R.n_rows.sum()!=16800 or R.n_clipped.sum()!=7:
        raise ValueError('EXPLAIN annual replay count/clip mismatch')
    if set((x.model,x.year) for x in R.itertuples()) != {(m,y) for m in cfg['models'] for y in cfg['years']}:
        raise ValueError('Missing fitted vintage')
    assert len(L)==30 and set(L.portfolio_order).issubset(set(range(25)))
    # calendar month aggregates preserve correlated 25 rows as *one* market state.
    monthly=(A.assign(abs_shap=lambda d:d.shap_value.abs())
             .groupby(['model','target_month','feature'],sort=True)
             .agg(mean_abs_shap=('abs_shap','mean'),mean_signed_shap=('shap_value','mean'),
                  n_portfolios=('portfolio_id','nunique')).reset_index())
    monthly['monthly_total_mean_abs']=monthly.groupby(['model','target_month']).mean_abs_shap.transform('sum')
    monthly['feature_share_abs']=monthly.mean_abs_shap/monthly.monthly_total_mean_abs
    yearly=(monthly.assign(year=lambda d:d.target_month.str[:4])
            .groupby(['model','year','feature'],sort=True)
            .agg(avg_month_mean_abs_shap=('mean_abs_shap','mean'),avg_month_share=('feature_share_abs','mean'),
                 n_months=('target_month','nunique')).reset_index())
    for model in ('RF-A','RF-B','XGB-A','XGB-B'):
        expected=96 if model.startswith('XGB') else 33
        n=int(monthly.loc[monthly.model==model].target_month.nunique())
        assert n==expected,(model,n,expected)
    gsum=(A.groupby('model').agg(n_feature_contribution_records=('feature','size'),
                                max_abs_additivity_error=('additivity_error',lambda x:float(np.max(np.abs(x)))),
                                n_clipped_records=('was_clipped','sum'), n_rows_exceeding_original_strict_additivity_check=('passes_original_1e_10_check',lambda x:int((~x).sum()))).reset_index())
    sens_monthly=(Sens.assign(abs_sensitivity=lambda d:d.sensitivity_delta_raw_variance.abs())
                  .groupby(['model','target_month','feature'],sort=True)
                  .agg(mean_abs_input_sensitivity=('abs_sensitivity','mean'),n_portfolios=('portfolio_id','nunique'))
                  .reset_index())
    assert set(Sens.model.unique())=={'HistGB-A','HistGB-B'} and len(Sens)>0
    # 2 selected case studies, scores only for existing RISK events.
    loss,eigen=checked_case_matrix_components(root,rawzip)
    weights=pd.read_csv(root/'outputs/nonlinear/risk_evaluation/RISK_GMVP_REBALANCE_WEIGHTS.csv')
    daily=pd.read_csv(root/'outputs/nonlinear/risk_evaluation/RISK_GMVP_DAILY.csv')
    case_events=pred[(pred.was_clipped)&(pred.target_month.isin(['2020-06','2023-04']))].copy()
    targets=pd.read_csv(panel,usecols=['target_month','portfolio_order','target_variance'])
    targets=targets[targets.target_month.isin(['2020-06','2023-04'])]
    case_events=case_events.merge(targets,on=['target_month','portfolio_order'],how='left',validate='one_to_one')
    assert len(case_events)==7 and case_events.target_variance.notna().all()
    case_events['floor_to_observed_variance_ratio']=case_events.target_variance/case_events.prediction_variance
    port=[]
    for m in ['2020-06','2023-04']:
        case=case_events[case_events.target_month==m]
        main=case.model.iloc[0]
        affected=set(case.portfolio_order.to_numpy(int))
        for model in (main,('HAR_Ridge' if m=='2020-06' else 'XGB-B'),'LedoitWolf-250','LH1500-EWMA40'):
            sel=weights[(weights.period==m)&(weights.method==model)]
            day=daily[(daily.period==m)&(daily.method==model)]
            if len(sel)!=25 or len(day)==0:raise ValueError('Frozen GMVP case missing')
            vv=sel.set_index('portfolio_order').target_weight
            gross=day.gross_return.to_numpy(float)
            port.append({'month':m,'model':model,'n_days':len(day),
                         'weight_at_floor_affected_assets':float(vv.loc[list(affected)].sum()),
                         'max_weight_at_rebalance':float(vv.max()),'n_assets_at_cap':int(np.sum(vv>=0.15-1e-7)),
                         'realized_month_return_compounded_gross':float(np.prod(1+gross)-1),
                         'realized_month_vol_annualized':float(np.std(gross,ddof=1)*np.sqrt(252))})
    frames={'EXPLAIN_MODEL_REBUILD_RECONCILIATION.csv':R,'EXPLAIN_ANNUAL_TRAINING_CUTOFF.csv':C,
            'EXPLAIN_SHAP_RAW_FEATURE_VALUES.csv':A,'EXPLAIN_SHAP_MONTHLY_GLOBAL.csv':monthly,
            'EXPLAIN_SHAP_YEARLY_GLOBAL.csv':yearly,'EXPLAIN_SHAP_BACKGROUND_PROVENANCE.csv':Bg,
            'EXPLAIN_SHAP_ADDITIVITY_AUDIT.csv':gsum,'EXPLAIN_RIDGE_CASE_LINEAR_CONTRIBUTIONS.csv':L,
            'EXPLAIN_XGB_APR2023_FEATURE_PERCENTILES.csv':Xp,'EXPLAIN_FLAGGED_PORTFOLIOS_AND_TARGETS.csv':case_events,
            'EXPLAIN_CASE_GAUSSIAN_COMPONENTS.csv':loss,'EXPLAIN_CASE_PRECISION_EIGENMODES.csv':eigen,
            'EXPLAIN_CASE_GMVP_CONSTRAINT_BRIDGE.csv':pd.DataFrame(port),
            'EXPLAIN_HISTGB_INPUT_SENSITIVITY_NOT_SHAP.csv':Sens,
            'EXPLAIN_HISTGB_MONTHLY_SENSITIVITY_NOT_SHAP.csv':sens_monthly,
            'EXPLAIN_EXPLANATION_METHOD_AUDIT.csv':Methods}
    for name,df in frames.items():
        df.to_csv(out/name,index=False,float_format='%.17g')
    result={'status':'PASS','n_old_files':442,'n_fit_states':len(R),'n_prediction_rows_reconciled':int(R.n_rows.sum()),
            'max_abs_raw_forecast_error':float(R.max_abs_raw_error.max()),
            'n_clipped_all':int(R.n_clipped.sum()),'n_clipped_case_assets':len(case_events),
            'shap_models':gsum.to_dict('records'),'n_shap_feature_contributions':len(A),
            'n_month_grouped_feature_rows':len(monthly), 'n_histgb_nonshap_sensitivity_rows':len(Sens),
            'n_shap_methods':int(Methods.is_shap.sum()), 'n_nonshap_methods':int((~Methods.is_shap).sum()), 'n_flagged_case_months':2,
            'max_case_gaussian_frozen_abs_error':float(loss.frozen_score_abs_error.max()),
            'runtime_seconds':round(time.time()-start,3)}
    (out/'EXPLAIN_BUILD_AUDIT.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print('EXPLAIN COMPLETE',json.dumps(result,indent=2),flush=True)
    return result


def finalize_parts(root:Path,rawzip:Path,out:Path, release_curation:bool=False, public_rebuild:bool=False):
    start=time.time()
    cfg=json.loads((root/'configs/nonlinear/EXPLAIN_PROTOCOL_LOCK.json').read_text())
    check_freeze(root,cfg,rawzip,release_curation=release_curation, public_rebuild=public_rebuild)
    parts=out/'parts'
    years=[(2018,2020),(2021,2023),(2024,2025)]
    grouped={}
    for tag in ['recon','shap','background','cutoffs','ridge','xgb_case_features','histgb_sensitivity','methods']:
        d=[]
        for st,ed in years:
            f=parts/f'EXPLAIN_{tag}_{st}_{ed}.csv'
            if not f.exists():raise ValueError(f'Missing partition {f}')
            if f.stat().st_size>10:d.append(pd.read_csv(f))
        if not d:raise ValueError(f'No part for {tag}')
        grouped[tag]=pd.concat(d,ignore_index=True)
    pred=pd.read_csv(root/'outputs/nonlinear/forecasts/FORECAST_MARGINAL_FORECASTS_2018_2025.csv')
    panel=root/'outputs/nonlinear/tables/FEATURE_ML_PANEL.csv'
    return complete_analysis(root,rawzip,out,cfg,pred,panel,grouped['recon'],grouped['shap'],
                             grouped['background'],grouped['cutoffs'],grouped['ridge'],grouped['xgb_case_features'],
                             grouped['histgb_sensitivity'],grouped['methods'],start)

def cli():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--zip',type=Path,required=True,help='Exact frozen FF25 archive; never bundled')
    p.add_argument('--out',type=Path,default=Path('outputs/nonlinear/explainability'))
    p.add_argument('--years',nargs='+',type=int,default=None)
    p.add_argument('--aggregate',action='store_true')
    p.add_argument('--public-rebuild',action='store_true',
                   help='Exact-source source-based mode, with input and scientific-result SHA checks')
    q=p.parse_args()
    if q.aggregate:finalize_parts(q.root,q.zip,q.out,release_curation=False,public_rebuild=q.public_rebuild)
    else:build(q.root,q.zip,q.out,q.years,release_curation=False,public_rebuild=q.public_rebuild)
if __name__=='__main__':cli()
