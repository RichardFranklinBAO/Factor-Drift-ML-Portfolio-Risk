"""Independent FORECAST forecast/matrix integrity audit. NO evaluation outcomes read or scored.

Run: python -m scripts.step_05_forecasting.audit_construction
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.nonlinear.forecasting.construct import MODELS, MONTHS, bridge_covariance, sha


def audit(root:Path=Path('.')) -> dict:
    out=root/'outputs/nonlinear/forecasts'
    auditdir=root/'outputs/nonlinear/audit'
    cfg=json.loads((root/'configs/nonlinear/FORECAST_PROTOCOL_LOCK.json').read_text())
    base=json.loads((auditdir/'FORECAST_TREE_FROZEN_ENTRY_HASHES.json').read_text())
    diffs=[]
    for member,priorhash in base['entries'].items():
        p=root.resolve().parent/member
        if not p.is_file() or sha(p)!=priorhash:
            diffs.append(member)
    # Existing TREE ZIP contains pytest's own cache metadata. Running the test suite
    # rewrites .pytest_cache/v/cache/nodeids; distinguish this disposable runtime
    # side effect from a modification to science code, configs, data, or documents.
    runtime_cache=[name for name in diffs if '/.pytest_cache/' in name]
    protected_diff=[name for name in diffs if '/.pytest_cache/' not in name]
    if protected_diff:raise AssertionError(f'Frozen TREE scientific files changed: {protected_diff[:20]}')
    if len(base['entries'])!=341:raise AssertionError('TREE archive must have 341 files')
    if cfg['FEATURE_panel_sha256'] != sha(root/'outputs/nonlinear/tables/FEATURE_ML_PANEL.csv'):
        raise AssertionError('FEATURE source panel changed')
    forecasts=pd.read_csv(out/'FORECAST_MARGINAL_FORECASTS_2018_2025.csv')
    if len(forecasts)!=28800 or set(forecasts.model)!=set(MODELS):raise AssertionError('Wrong forecast count/models')
    if forecasts.target_month.nunique()!=96 or forecasts.target_month.unique().tolist()!=MONTHS:
        # Data sorted by model, so unique months still chronological.
        raise AssertionError('Expected 96 ordered months')
    if forecasts.groupby(['target_month','model']).size().ne(25).any():raise AssertionError('Incomplete portfolio/month')
    if forecasts.duplicated(['target_month','model','portfolio_order']).any():raise AssertionError('Duplicate forecast')
    if any(t in forecasts.columns for t in ('target_variance','qlike','mse','mae','realized_return')):
        raise AssertionError('RISK observed outcomes not allowed in FORECAST forecast output')
    if (forecasts.decision_date>=forecasts.target_first_day).any() or forecasts.target_month.max()>'2025-12':
        raise AssertionError('Non-as-of date or 2026')
    if forecasts.prediction_variance.min()<cfg['floor']:raise AssertionError('FORECAST floor violated')
    if not np.isfinite(forecasts.prediction_variance).all():raise AssertionError('Nonfinite predicted risk')
    corr=np.load(out/'FORECAST_COMMON_LW_CORRELATIONS.npy',allow_pickle=False)
    cov=np.load(out/'FORECAST_COVARIANCE_MATRICES_2018_2025.npy',allow_pickle=False)
    comps=np.load(out/'FORECAST_FROZEN_ORIGINAL_COMPARATORS.npy',allow_pickle=False)
    if corr.shape!=(96,25,25) or cov.shape!=(1152,25,25) or comps.shape!=(192,25,25):
        raise AssertionError('FORECAST matrix count/shape wrong')
    corrmeta=pd.read_csv(out/'FORECAST_COMMON_LW_CORRELATIONS_METADATA.csv')
    covmeta=pd.read_csv(out/'FORECAST_COVARIANCE_MATRICES_METADATA.csv')
    compmeta=pd.read_csv(out/'FORECAST_FROZEN_ORIGINAL_COMPARATORS_METADATA.csv')
    if len(corrmeta)!=96 or len(covmeta)!=1152 or len(compmeta)!=192:raise AssertionError('FORECAST matrix metadata count wrong')
    if not np.isfinite(corr).all() or not np.isfinite(cov).all() or not np.isfinite(comps).all():
        raise AssertionError('Nonfinite matrices')
    month_map={m:i for i,m in enumerate(MONTHS)}
    maxdiag=0.
    min_eig=np.inf
    max_cond=0.
    for i,r in enumerate(covmeta.itertuples()):
        sub=forecasts[(forecasts.model==r.model)&(forecasts.target_month==r.target_month)].sort_values('portfolio_order')
        if len(sub)!=25:raise AssertionError('Metadata/forecast key mismatch')
        v=sub.prediction_variance.to_numpy(float)
        cm=corr[month_map[r.target_month]]
        implied=bridge_covariance(v,cm)
        if not np.allclose(implied,cov[i],rtol=2e-13,atol=1e-16):
            raise AssertionError('Covariance bridge reconstruction mismatch')
        maxdiag=max(maxdiag,float(np.max(np.abs(np.diag(cov[i])-v))))
        vals=np.linalg.eigvalsh(cov[i]);min_eig=min(min_eig,float(vals[0]));max_cond=max(max_cond,float(vals[-1]/vals[0]))
    if min_eig<=0:raise AssertionError('FORECAST SPD failed')
    if any('2026' in str(x) for x in forecasts.target_month.unique()):raise AssertionError('Quarantine failed')
    for i in range(96):
        if np.max(np.abs(corr[i]-corr[i].T))>1e-12 or not np.allclose(np.diag(corr[i]),1,rtol=0,atol=1e-12):
            raise AssertionError('Correlation not symmetric unit diagonal')
        np.linalg.cholesky(corr[i])
    for c in comps: np.linalg.cholesky(c)
    fits=pd.read_csv(auditdir/'FORECAST_ANNUAL_REFIT_LOG.csv')
    if len(fits)!=72 or fits.groupby('refit_year').size().ne(9).any():
        raise AssertionError('Expected 9 supervised estimators fitted in 8 January years')
    if any(r.max_training_target_month!=f'{r.refit_year-1}-12' for r in fits.itertuples()):
        raise AssertionError('Refit cutoff error')
    flags=forecasts.groupby('model').was_clipped.sum().astype(int).to_dict()
    result={
        'status':'PASS_WITH_CONDITIONING_WARNING',
        'n_original_TREE_files_unchanged':len(base['entries'])-len(diffs),
        'n_TREE_scientific_files_modified':len(protected_diff),
        'n_TREE_runtime_cache_files_changed':len(runtime_cache),
        'n_forecast_rows':len(forecasts), 'n_months':96,
        'n_common_correlations':len(corr),'n_hybrid_covariances':len(cov),
        'n_frozen_original_comparators':len(comps),'n_annual_supervised_fits':len(fits),
        'n_clipped':int(forecasts.was_clipped.sum()),'clipping_by_model':flags,
        'min_hybrid_eigenvalue':min_eig,'max_hybrid_condition_number':max_cond,
        'n_matrices_condition_above_1e8':int((covmeta.condition_number>1e8).sum()),
        'max_hybrid_diagonal_error':maxdiag,
        'no_RISK_scoring':True,'no_2026_target':True,
        'forecasting_protocol_sha256':sha(root/'configs/nonlinear/FORECAST_PROTOCOL_LOCK.json')}
    (auditdir/'FORECAST_INDEPENDENT_CONSTRUCTION_QA.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    return result

if __name__=='__main__':
    print(json.dumps(audit(),indent=2,sort_keys=True))
