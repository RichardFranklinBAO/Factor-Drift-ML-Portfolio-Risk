"""RISK synthetic-only Gaussian numerical preflight; no realized 2018–2025 outcomes."""
from __future__ import annotations
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular, cho_solve


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gaussian_one(s, x):
    L=np.linalg.cholesky(s)
    logdet=float(2*np.log(np.diag(L)).sum())
    a=solve_triangular(L, np.asarray(x), lower=True, check_finite=True)
    quad=np.sum(a*a,axis=0)
    return logdet,quad


def verify_lock(root:Path, cfg:dict, raw_zip:Path|None=None)->dict:
    res={}
    for name,expected in cfg['source_sha256'].items():
        p=(root/cfg['input_paths_relative'][name]) if name in cfg['input_paths_relative'] else (Path(raw_zip) if raw_zip is not None else Path(__import__('os').environ['FF25_ZIP']) if __import__('os').environ.get('FF25_ZIP') else Path('__MISSING_FF25_INPUT__'))
        got=sha(p)
        if got!=expected:raise ValueError(f'Immutable input changed: {name}: {got} != {expected}')
        res[name]=got
    return res


def preflight(root:Path,config_path:Path, out:Path, *, raw_zip:Path|None=None):
    cfg=json.loads(config_path.read_text())
    if cfg['protocol_id']!='RISK-LOCKED-BEFORE-SCORING':raise ValueError('wrong RISK protocol')
    identity=verify_lock(root,cfg,raw_zip)
    F=root/'outputs/nonlinear/forecasts'
    sigma=np.load(F/'FORECAST_COVARIANCE_MATRICES_2018_2025.npy',mmap_mode='r')
    meta=pd.read_csv(F/'FORECAST_COVARIANCE_MATRICES_METADATA.csv')
    rng=np.random.default_rng(20261109)
    rows=[]
    for flag in cfg['flagged_events']:
        i=meta.index[(meta.model==flag['model'])&(meta.target_month==flag['month'])]
        if len(i)!=1:raise ValueError('flagged matrix missing')
        ix=int(i[0]);s=np.asarray(sigma[ix]);L=np.linalg.cholesky(s)
        for trial in range(10):
            z=rng.standard_normal(25);r=L@z
            ld, q=gaussian_one(s,r)
            ref=float(z@z)
            alt=float(r@cho_solve((L,True),r))
            slog=np.linalg.slogdet(s)[1]
            err=abs(float(q)-ref);rel=err/max(abs(ref),1.0)
            alt_err=abs(float(q)-alt);alt_rel=alt_err/max(abs(alt),1.0)
            ld_err=abs(ld-slog)
            if not (rel<=cfg['scoring_numerical']['synthetic_relative_tolerance'] or err<=cfg['scoring_numerical']['synthetic_absolute_tolerance']):
                raise ArithmeticError(f'Cholesky synthetic identity failed: {flag}, {trial}: {rel}')
            if not (alt_rel<=cfg['scoring_numerical']['synthetic_relative_tolerance'] or alt_err<=cfg['scoring_numerical']['synthetic_absolute_tolerance']):
                raise ArithmeticError(f'Alternative solver discrepancy: {flag} {trial}, rel={alt_rel}')
            if ld_err>cfg['scoring_numerical']['logdet_absolute_tolerance']:
                raise ArithmeticError(f'logdet mismatch: {flag} {trial}, abs={ld_err}')
            rows.append({'model':flag['model'],'target_month':flag['month'],'trial':trial,'forecast_condition':float(meta.loc[ix,'condition_number']),
                         'synthetic_quadratic_known':ref,'cholesky_quadratic':float(q),'cho_solve_quadratic':alt,
                         'relative_error_vs_known':rel,'relative_error_vs_cho_solve':alt_rel,
                         'logdet_abs_delta_vs_slogdet':ld_err})
    d=pd.DataFrame(rows)
    out.mkdir(parents=True,exist_ok=True)
    d.to_csv(out/'RISK_SYNTHETIC_PREFLIGHT.csv',index=False,float_format='%.17g')
    report={'status':'PASS_SYNTHETIC_PRE_SCORE','n_flagged_matrices':2,'n_synthetic_vectors':len(d),
            'max_relative_error_vs_known':float(d.relative_error_vs_known.max()),
            'max_relative_error_vs_alternative_solver':float(d.relative_error_vs_cho_solve.max()),
            'max_logdet_abs_delta':float(d.logdet_abs_delta_vs_slogdet.max()),
            'inputs_verified':len(identity),'protocol_sha256':sha(config_path),
            'realized_evaluation_outcomes_read':False}
    (out/'RISK_SYNTHETIC_PREFLIGHT.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

if __name__=='__main__':
    import argparse
    arg=argparse.ArgumentParser();arg.add_argument('--zip',type=Path,default=None);arg.add_argument('--out',type=Path,default=Path('outputs/nonlinear/risk_evaluation'))
    a=arg.parse_args()
    root=Path.cwd()
    print(json.dumps(preflight(root,root/'configs/nonlinear/RISK_SCORE_PROTOCOL_LOCK.json',a.out,raw_zip=a.zip),indent=2))
