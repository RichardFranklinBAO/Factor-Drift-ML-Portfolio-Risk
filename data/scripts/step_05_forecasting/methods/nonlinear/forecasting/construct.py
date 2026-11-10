"""FORECAST forecasting and covariance assembly — NEVER SCORES TEST OUTCOMES.

Reads supervised targets only from historical prefix completed before each January
refit. Forecast horizon 2018-01 to 2025-12; 2026 raw outcomes are quarantined.

Usage:
  OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    python -m src.nonlinear.forecasting.construct --zip /path/to/25_Portfolios_5x5_Daily_CSV.zip \
       --out outputs/nonlinear
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
import sklearn
import xgboost

from src.data.load_french import parse_official_zip
from src.nonlinear.linear_models.baselines import build_regressor
from src.nonlinear.tree_models.models import learner, candidate_grid
from src.models.cov_baselines import ledoit_wolf_cov
from src.models.stage3 import factor_risk_cov, Stage3Config
from src.diagnostics.subspace import pca_loadings
from src.nonlinear.build_panel import EXPECTED_FF25_COLUMNS

MONTHS = pd.period_range('2018-01', '2025-12', freq='M').astype(str).tolist()
MODELS = ('Persistence','Rolling250','EWMA40','HAR_OLS','HAR_Ridge','Ridge_FullA',
          'RF-A','RF-B','HistGB-A','HistGB-B','XGB-A','XGB-B')
FROZEN_ZIP_SHA = '820936bd308756c3f66afbb211c9a2a929fed5f8fcf6253fc8a1dfbe2f7c7276'
META = ['portfolio_id','portfolio_order','target_month','sample_split','decision_date','max_feature_raw_date',
        'target_first_day','target_last_day','label_available_at']
FEATURES_FIXED = ['own_sq_mean_250','own_ewma_sq_hl40']


def sha(path:Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_lock(lock_path:Path,panel_path:Path,linear_models_path:Path,tree_models_path:Path,linear_models_sel:Path,tree_models_sel:Path) -> dict:
    p=json.loads(Path(lock_path).read_text())
    assert p['protocol_id']=='FORECAST-LOCKED-BEFORE-FORECASTING' and p['forecast_months']==['2018-01','2025-12']
    for name,path,key in [('panel',panel_path,'FEATURE_panel_sha256'),('linear_models',linear_models_path,'LINEAR_config_sha256'),
                          ('tree_models',tree_models_path,'TREE_config_sha256'),('linear_modelsselection',linear_models_sel,'LINEAR_selected_parameters_sha256'),
                          ('tree_modelsselection',tree_models_sel,'TREE_selected_parameters_sha256')]:
        if sha(path)!=p[key]: raise ValueError(f'Frozen input SHA changed: {name}')
    linear_models=json.loads(linear_models_path.read_text());tree_models=json.loads(tree_models_path.read_text())
    if p['feature_A']!=tree_models['A_features'] or p['feature_B_extra']!=tree_models['B_extra_features'] or p['HAR_features']!=linear_models['har_predictors']:
        raise ValueError('Frozen feature schema changed')
    if p['floor']!=1e-10 or p['model_names']!=list(MODELS):raise ValueError('Unexpected model/floor')
    if p['library_versions']['scikit_learn']!=sklearn.__version__ or p['library_versions']['xgboost']!=xgboost.__version__:
        raise ValueError('Pinned ML library versions changed')
    chosen=pd.read_csv(tree_models_sel)
    if set(chosen.family)!={'RF','HistGB','XGB'}: raise ValueError('Unexpected family')
    selected={r.family:json.loads(r.hyperparameters_json) for r in chosen.itertuples()}
    if selected!=p['TREE_selected_A_hyperparameters']:raise ValueError('Frozen TREE selection changed')
    for family,hp in selected.items():
        if hp not in candidate_grid(tree_models,family):raise ValueError('Parameters outside original TREE grid')
    ridge=pd.read_csv(linear_models_sel).set_index('model').selected_alpha.to_dict()
    if ridge!=p['ridge_alpha']: raise ValueError('Frozen Ridge alpha changed')
    return p


def read_features_only(panel:Path, a:list[str], b:list[str])->pd.DataFrame:
    """Never load the evaluation target label column into RAM."""
    df=pd.read_csv(panel,usecols=META+a+b)
    df=df.loc[df.target_month.ge('2018-01') & df.target_month.le('2025-12')].copy()
    df=df.sort_values(['target_month','portfolio_order'],kind='stable').reset_index(drop=True)
    if len(df)!=2400 or df.target_month.drop_duplicates().tolist()!=MONTHS or df.groupby('target_month').size().ne(25).any():
        raise ValueError('2018–2025 features must have exactly 96 groups of 25')
    if (pd.to_datetime(df.max_feature_raw_date)>=pd.to_datetime(df.target_first_day)).any():
        raise ValueError('Future feature timestamp')
    if (df.portfolio_order.unique()!=np.arange(25)).any():raise ValueError('Unstable portfolio ordering')
    if df[a+b].isna().any().any() or not np.isfinite(df[a+b].to_numpy(float)).all():raise ValueError('Bad feature')
    if df.groupby('target_month')[b].nunique().max().max()!=1:raise ValueError('Drift variables not shared monthly')
    if 'target_variance' in df.columns:raise AssertionError('Future outcomes loaded')
    return df


def read_completed_training_labels(panel:Path,year:int,a:list[str],b:list[str]) -> pd.DataFrame:
    """Load only the contiguous completed historical prefix through December year-1.

    No 2025 target can be loaded by this function; no 2026 rows exist in panel.
    """
    if not 2018<=year<=2025: raise ValueError('Year outside FORECAST')
    max_month=f'{year-1}-12'; cutoff=f'{year-1}-12-31'
    nrows=(year-2000)*12*25
    cols=META+a+b+['target_variance']
    d=pd.read_csv(panel,usecols=cols,nrows=nrows)
    if len(d)!=nrows or d.target_month.min()!='2000-01' or d.target_month.max()!=max_month:
        raise ValueError('Non-asof historical training prefix')
    if (d.target_month>max_month).any() or (d.label_available_at>cutoff).any():
        raise ValueError('Training includes future labels')
    if d.target_month.nunique()!=12*(year-2000) or d.groupby('target_month').size().ne(25).any():
        raise ValueError('Invalid training-group size')
    if not np.isfinite(d[a+b+['target_variance']].to_numpy(float)).all() or d.target_variance.le(0).any():
        raise ValueError('Nonfinite/nonpositive training data')
    return d


def read_past_returns(zip_path:Path) -> pd.DataFrame:
    if sha(zip_path)!=FROZEN_ZIP_SHA:raise ValueError('FF25 ZIP frozen SHA mismatch')
    raw,_=parse_official_zip(zip_path)
    # Hard quarantine 2026: remove before computing any covariance or other stats.
    ret=raw.loc['1994-01-01':'2025-12-31'].copy()
    if tuple(ret.columns)!=EXPECTED_FF25_COLUMNS or ret.isna().any().any() or not np.isfinite(ret.to_numpy()).all():
        raise ValueError('Raw FF25 order/missing data changed')
    return ret


def past_only_at_month(ret:pd.DataFrame, first_target:str)->tuple[pd.DataFrame,str]:
    past=ret.loc[ret.index < pd.Timestamp(first_target)]
    if len(past)<1500:raise ValueError('Not enough past data')
    decision=str(past.index[-1].date())
    if past.index.max()>=pd.Timestamp(first_target):raise AssertionError('Future returns in past-only history')
    return past,decision


def previous_month_variance(past:pd.DataFrame, current_month:str)->np.ndarray:
    prev=str(pd.Period(current_month,freq='M')-1)
    vals=past.loc[past.index.to_period('M')==pd.Period(prev)].to_numpy(float)
    if vals.shape[1]!=25 or len(vals)==0:raise ValueError('Previous month not completed')
    return np.mean(np.square(vals),axis=0)


def normalized_lw_correlation(past:pd.DataFrame)->tuple[np.ndarray,np.ndarray]:
    x=past.iloc[-250:].to_numpy(float)
    # Historical LW exactly: raw, centered-sample convention, same 250 days for all methods.
    s=LedoitWolf(assume_centered=False).fit(x).covariance_
    s=(s+s.T)*0.5
    d=np.diag(s)
    if not np.isfinite(d).all() or (d<=0).any():raise ValueError('Invalid LW variance diagonal')
    r=s/np.sqrt(np.outer(d,d))
    r=(r+r.T)*0.5
    if np.linalg.eigvalsh(r)[0]<=0: raise ValueError('LW correlation not SPD')
    if np.max(np.abs(np.diag(r)-1))>1e-12:raise ValueError('LW correlation unit diagonal failed')
    return r,s


def bridge_covariance(v:np.ndarray,r:np.ndarray)->np.ndarray:
    v=np.asarray(v,dtype=float).reshape(-1)
    if v.shape!=(25,) or not np.isfinite(v).all() or np.min(v)<=0:raise ValueError('Nonpositive marginal')
    if r.shape!=(25,25) or not np.isfinite(r).all() or not np.allclose(r,r.T,rtol=0,atol=1e-13):
        raise ValueError('Invalid correlation')
    sig=np.sqrt(v)[:,None]*r*np.sqrt(v)[None,:]
    if not np.allclose(np.diag(sig),v,rtol=1e-12,atol=1e-16):raise ValueError('Diagonal inconsistent')
    # No SPD repair/floor; fail visibly on any invalid covariance.
    np.linalg.cholesky(sig)
    return sig


def matrix_diagnostics(s:np.ndarray, v:np.ndarray|None=None)->dict:
    if s.shape!=(25,25) or not np.isfinite(s).all():raise ValueError('Bad 25x25')
    sym=float(np.max(np.abs(s-s.T)))
    if sym>1e-12:raise ValueError('Asymmetric forecast')
    eig=np.linalg.eigvalsh(s);min_eig=float(eig[0]);max_eig=float(eig[-1])
    if min_eig<=0:raise ValueError('Non-SPD covariance')
    np.linalg.cholesky(s)
    sign, logdet=np.linalg.slogdet(s)
    if sign<=0 or not np.isfinite(logdet) or not np.isfinite(np.linalg.solve(s,np.ones(25))).all():
        raise ValueError('Matrix solve failed')
    if v is not None and not np.allclose(np.diag(s),v,rtol=1e-12,atol=1e-16):
        raise ValueError('Diagonal wrong')
    return {'min_eigenvalue':min_eig,'max_eigenvalue':max_eig,'condition_number':float(max_eig/min_eig),
            'symmetry_max_abs':sym,'diag_max_abs':0.0 if v is None else float(np.max(np.abs(np.diag(s)-v))),
            'finite_cholesky':True,'finite_logdet':True,'finite_solve':True}


def _forecasts_one_year(yr:int, annual_features:pd.DataFrame, train:pd.DataFrame,
                        cfg:dict,linear_models:dict,tree_models:dict,ret:pd.DataFrame,protocol_hash:str):
    cutoff=f'{yr-1}-12-31';floor=cfg['floor'];a=cfg['feature_A'];b=cfg['feature_B_extra']
    logs=[]; outputs=[]
    training_months=train.target_month.nunique()
    if len(annual_features)!=300 or training_months!=(yr-2000)*12:
        raise ValueError('Annual month panel mismatch')
    forecast_features={}
    model_predictions={}
    for modelname in ('HAR_OLS','HAR_Ridge','Ridge_FullA'):
        hp=None if modelname=='HAR_OLS' else cfg['ridge_alpha'][modelname]
        features=cfg['HAR_features'] if modelname in ('HAR_OLS','HAR_Ridge') else a
        mod=build_regressor(modelname,hp)
        t0=perf_counter()
        mod.fit(train[features].to_numpy(float),train.target_variance.to_numpy(float))
        secs=perf_counter()-t0
        model_predictions[modelname]=mod.predict(annual_features[features].to_numpy(float))
        logs.append({'model':modelname,'refit_year':yr,'training_cutoff':cutoff,'n_training_months':training_months,
                     'n_training_rows':len(train),'fit_seconds':round(secs,6),'n_features':len(features),
                     'max_training_target_month':train.target_month.max(),'max_training_label_available_at':train.label_available_at.max(),
                     'fitted_parameters_json':json.dumps({'alpha':hp},sort_keys=True),'input_columns':'|'.join(features)})
    for family in ('RF','HistGB','XGB'):
        hp=cfg['TREE_selected_A_hyperparameters'][family]
        for fs in ('A','B'):
            cols=a+(b if fs=='B' else [])
            mod=learner(tree_models,family,hp)
            t0=perf_counter()
            mod.fit(train[cols].to_numpy(float),train.target_variance.to_numpy(float))
            secs=perf_counter()-t0
            mid=f'{family}-{fs}'
            model_predictions[mid]=mod.predict(annual_features[cols].to_numpy(float))
            logs.append({'model':mid,'refit_year':yr,'training_cutoff':cutoff,'n_training_months':training_months,
                         'n_training_rows':len(train),'fit_seconds':round(secs,6),'n_features':len(cols),
                         'max_training_target_month':train.target_month.max(),'max_training_label_available_at':train.label_available_at.max(),
                         'fitted_parameters_json':json.dumps(hp,sort_keys=True,separators=(',',':')),'input_columns':'|'.join(cols)})

    # Unfitted methods update their known as-of input per month; no future label read.
    for month, chunk in annual_features.groupby('target_month',sort=True):
        chunk=chunk.sort_values('portfolio_order')
        idx=chunk.index.to_numpy(dtype=int)
        if len(idx)!=25 or chunk.portfolio_order.tolist()!=list(range(25)):
            raise ValueError('Annual portfolio index mismatch')
        past,decision=past_only_at_month(ret,chunk.target_first_day.iloc[0])
        if chunk.decision_date.unique().tolist()!=[decision]:raise ValueError('Wrong month-end decision')
        fixed={
            'Persistence':previous_month_variance(past,month),
            'Rolling250':chunk.own_sq_mean_250.to_numpy(float),
            'EWMA40':chunk.own_ewma_sq_hl40.to_numpy(float)
        }
        loc_idx=np.flatnonzero(annual_features.target_month.eq(month).to_numpy())
        assert len(loc_idx)==25
        for modelname in MODELS:
            raw=np.asarray(fixed[modelname] if modelname in fixed else model_predictions[modelname][loc_idx],float)
            if raw.shape!=(25,) or not np.isfinite(raw).all():raise ValueError('Invalid forecast')
            for r,v in zip(chunk.itertuples(),raw):
                outputs.append({'model':modelname,'target_month':month,'portfolio_id':r.portfolio_id,
                                'portfolio_order':int(r.portfolio_order),'decision_date':r.decision_date,
                                'target_first_day':r.target_first_day,'target_last_day':r.target_last_day,
                                'refit_year':yr,'training_cutoff':cutoff if modelname not in fixed else 'no_supervised_fit',
                                'last_training_target_month':f'{yr-1}-12' if modelname not in fixed else 'not_applicable',
                                'feature_schema_sha256':hashlib.sha256('|'.join(a+(b if modelname.endswith('-B') else [])).encode()).hexdigest()
                                if modelname.startswith(('RF-','HistGB-','XGB-')) or modelname=='Ridge_FullA' else hashlib.sha256('|'.join(cfg['HAR_features'] if modelname in ('HAR_OLS','HAR_Ridge') else ['own_sq_mean_250','own_ewma_sq_hl40','previous_month_return_history']).encode()).hexdigest(),
                                'protocol_sha256':protocol_hash,'prediction_variance_raw':float(v),
                                'prediction_variance':float(max(v,floor)),
                                'was_clipped':bool(v<floor),'was_nonpositive_raw':bool(v<=0)})
    return outputs,logs


def _sort_projections(pred:pd.DataFrame)->pd.DataFrame:
    d=pred.sort_values(['model','target_month','portfolio_order'],kind='stable').reset_index(drop=True)
    if len(d)!=28800 or d.model.nunique()!=12 or d.groupby(['model','target_month']).size().ne(25).any():
        raise ValueError('Missing or duplicate forecast rows')
    if d.duplicated(['model','target_month','portfolio_order']).any() or d.target_month.nunique()!=96:
        raise ValueError('Forecast keys not unique')
    if (d.decision_date>=d.target_first_day).any() or (d.target_month>'2025-12').any():
        raise ValueError('Forecast dates leaked')
    if 'target_variance' in d.columns or 'qlike' in d.columns or 'squared_error' in d.columns:
        raise ValueError('RISK scoring column illegally present')
    if d.prediction_variance.le(0).any() or d.prediction_variance.isna().any():raise ValueError('Nonpositive forecast')
    return d


def build(panel:Path,zip_path:Path,linear_models_path:Path,tree_models_path:Path,linear_models_sel:Path,tree_models_sel:Path,lock:Path,out:Path)->dict:
    cfg=load_lock(lock,panel,linear_models_path,tree_models_path,linear_models_sel,tree_models_sel)
    if sha(zip_path)!=cfg['official_ff25_zip_sha256']:raise ValueError('Official ZIP mismatch')
    panel_features=read_features_only(panel,cfg['feature_A'],cfg['feature_B_extra'])
    ret=read_past_returns(zip_path)
    linear_models=json.loads(linear_models_path.read_text());tree_models=json.loads(tree_models_path.read_text());protocol_hash=sha(lock)
    marginal=[];fitlog=[]
    for year in range(2018,2026):
        print(f'FORECAST annual as-of refit: {year} [labels <= {year-1}-12]',flush=True)
        training=read_completed_training_labels(panel,year,cfg['feature_A'],cfg['feature_B_extra'])
        yrfeat=panel_features.loc[panel_features.target_month.str.startswith(str(year))].reset_index(drop=True)
        predictions,logs=_forecasts_one_year(year,yrfeat,training,cfg,linear_models,tree_models,ret,protocol_hash)
        marginal.extend(predictions);fitlog.extend(logs)
    d=_sort_projections(pd.DataFrame(marginal))
    output_root=out/'forecasts';output_root.mkdir(parents=True,exist_ok=True)
    audit_dir=out/'audit';audit_dir.mkdir(parents=True,exist_ok=True)
    pred_path=output_root/'FORECAST_MARGINAL_FORECASTS_2018_2025.csv'
    d.to_csv(pred_path,index=False,float_format='%.17g')
    print(f'FORECAST marginal forecasts: {len(d):,}; clip events {int(d.was_clipped.sum())}',flush=True)

    corrs=[];hybrid=[];comps=[];monthmeta=[];hybmeta=[];cmpmeta=[];common_diag=[]
    for month,chunk in d.groupby('target_month',sort=True):
        asof=chunk.decision_date.iloc[0]
        past,check_asof=past_only_at_month(ret,chunk.target_first_day.iloc[0])
        if asof!=check_asof or len(past)<1500:raise ValueError('As-of/cov past mismatch')
        common,raw_lw=normalized_lw_correlation(past)
        # Verify LW bridge identity and original LW estimator (make_spd) near machine precision.
        rawdiag=np.diag(raw_lw)
        identity=np.sqrt(rawdiag)[:,None]*common*np.sqrt(rawdiag)[None,:]
        if not np.allclose(identity,raw_lw,rtol=1e-12,atol=1e-16):raise ValueError('LW bridge identity failed')
        lw_original=ledoit_wolf_cov(past.iloc[-250:].to_numpy(float))
        lw_delta=float(np.max(np.abs(lw_original-raw_lw)))
        if lw_delta>1e-10:raise ValueError('Raw LW differs unexpectedly from frozen LW')
        longbasis=pca_loadings(past.iloc[-1500:].to_numpy(float),5)[0]
        long_original=factor_risk_cov(longbasis,past.iloc[-250:].to_numpy(float),half_life_days=40.0)
        for name,mat in (('LedoitWolf-250',lw_original),('LH1500-EWMA40',long_original)):
            met=matrix_diagnostics(mat)
            comps.append(mat)
            cmpmeta.append({'model':name,'target_month':month,'decision_date':asof,
                            'first_target_day':chunk.target_first_day.iloc[0], 'raw_return_first_date':str(past.index[-250].date()) if name=='LedoitWolf-250' else str(past.index[-1500].date()),
                            'frozen_original_method':True,**met})
        common_diag.append({'target_month':month,'decision_date':asof,'raw_window_first_day':str(past.index[-250].date()),
                           'raw_window_last_day':str(past.index[-1].date()),'window_rows':250,
                           'correlation_min_eig':float(np.linalg.eigvalsh(common)[0]),
                           'raw_LW_to_original_max_abs':lw_delta,
                           'LW_reconstructed_max_abs':float(np.max(np.abs(identity-raw_lw)))})
        corrs.append(common)
        monthmeta.append({'target_month':month,'decision_date':asof,'first_target_day':chunk.target_first_day.iloc[0],
                          'last_target_day':chunk.target_last_day.iloc[0],
                          'portfolio_order_sha256':hashlib.sha256('|'.join(EXPECTED_FF25_COLUMNS).encode()).hexdigest()})
        for name in MODELS:
            vals=chunk.loc[chunk.model.eq(name)].sort_values('portfolio_order')
            if len(vals)!=25 or vals.portfolio_order.tolist()!=list(range(25)):
                raise ValueError('Missing model-month portfolio forecast')
            v=vals.prediction_variance.to_numpy(float)
            s=bridge_covariance(v,common)
            met=matrix_diagnostics(s,v)
            hybrid.append(s)
            hybmeta.append({'model':name,'target_month':month,'decision_date':asof,
                            'first_target_day':chunk.target_first_day.iloc[0],**met})
    corrs=np.stack(corrs);hybrid=np.stack(hybrid);comps=np.stack(comps)
    if corrs.shape!=(96,25,25) or hybrid.shape!=(1152,25,25) or comps.shape!=(192,25,25):
        raise ValueError('FORECAST matrix count differs from protocol')
    for basename,arr in [('FORECAST_COMMON_LW_CORRELATIONS',corrs),('FORECAST_COVARIANCE_MATRICES_2018_2025',hybrid),
                         ('FORECAST_FROZEN_ORIGINAL_COMPARATORS',comps)]:
        # np.save writes deterministic NPY binary; each array has a separate ordered metadata CSV.
        np.save(output_root/f'{basename}.npy',arr,allow_pickle=False)
    for name,rows in [('FORECAST_COMMON_LW_CORRELATIONS_METADATA.csv',monthmeta),
                      ('FORECAST_COVARIANCE_MATRICES_METADATA.csv',hybmeta),
                      ('FORECAST_FROZEN_ORIGINAL_COMPARATORS_METADATA.csv',cmpmeta),
                      ('FORECAST_COMMON_LW_NUMERICAL_QA.csv',common_diag)]:
        pd.DataFrame(rows).to_csv(output_root/name,index=False,float_format='%.17g')
    pd.DataFrame(fitlog).sort_values(['refit_year','model']).to_csv(audit_dir/'FORECAST_ANNUAL_REFIT_LOG.csv',index=False,float_format='%.17g')
    # Provenance: index is sorted model then month then portfolio; matrix index is sorted month then model.
    allfiles=sorted(output_root.iterdir())
    result={'status':'BUILT_AND_MATH_QA_PASS','n_months':96,'n_forecast_methods':12,
            'n_marginal_rows':len(d),'n_common_lw_correlations':len(corrs),
            'n_hybrid_covariances':len(hybrid),'n_frozen_comparator_covariances':len(comps),
            'n_annual_supervised_fits':len(fitlog),'n_clipped':int(d.was_clipped.sum()),
            'n_nonpositive_raw':int(d.was_nonpositive_raw.sum()),
            'max_hybrid_condition_number':float(pd.DataFrame(hybmeta).condition_number.max()),
            'min_hybrid_eigenvalue':float(pd.DataFrame(hybmeta).min_eigenvalue.min()),
            'source_zip_sha256':sha(zip_path),'panel_sha256':sha(panel),
            'forecasting_protocol_sha256':protocol_hash,'file_sha256':{p.name:sha(p) for p in allfiles},
            'no_outcome_scoring':True,'no_GMVP_or_SHAP':True,'no_2026_data':True,
            'python':platform.python_version(),'sklearn':sklearn.__version__,'xgboost':xgboost.__version__}
    (audit_dir/'FORECAST_CONSTRUCTION_SUMMARY.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description='FORECAST as-of construction only: NO scoring')
    p.add_argument('--zip',required=True,type=Path)
    p.add_argument('--panel',default='outputs/nonlinear/tables/FEATURE_ML_PANEL.csv',type=Path)
    p.add_argument('--linear_models-config',default='configs/nonlinear/LINEAR_MODEL_CONFIGS.json',type=Path)
    p.add_argument('--tree_models-config',default='configs/nonlinear/TREE_MODEL_PROTOCOL.json',type=Path)
    p.add_argument('--linear_models-selected',default='outputs/nonlinear/tables/LINEAR_SELECTED_PARAMETERS.csv',type=Path)
    p.add_argument('--tree_models-selected',default='outputs/nonlinear/tables/TREE_SELECTED_HYPERPARAMETERS.csv',type=Path)
    p.add_argument('--protocol',default='configs/nonlinear/FORECAST_PROTOCOL_LOCK.json',type=Path)
    p.add_argument('--out',default='outputs/nonlinear',type=Path)
    a=p.parse_args()
    print(json.dumps(build(a.panel,a.zip,a.linear_models_config,a.tree_models_config,a.linear_models_selected,a.tree_models_selected,a.protocol,a.out),indent=2),flush=True)
if __name__=='__main__':main()
