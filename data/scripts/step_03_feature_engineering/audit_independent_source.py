#!/usr/bin/env python3
"""Read-only Mac/Linux portability audit without an RELEASE.1 backup.

Uses locally available *exact-vintage* FF25 ZIP; never uploads, writes, or
redistributes FF25 observations. It verifies frozen code hashes and reproduces
all 7,800 rows using the locked panel builder, with a second independent
computation of target and eight numerical A features.

IMPORTANT: this is NOT a Linux-frozen-FEATURE rowwise equivalence test, nor a release
certificate or permission to bypass any LINEAR/TREE locked hash.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

SOURCE_SHA = '820936bd308756c3f66afbb211c9a2a929fed5f8fcf6253fc8a1dfbe2f7c7276'
FROZEN_FEATURE = '226273727b3005fa5d63a49a7a3f350cb296f1279f6d2bdb3e634a05375c5ba2'
B_LIMITS = {'pca_projector_distance':1e-9,'pca_short_eigengap_ratio':1e-11}
A_LIMIT=1e-11
TARGET_LIMIT=1e-12

def sha(path: Path)->str:
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''):
            h.update(part)
    return h.hexdigest()

def compare_frames(computed: pd.DataFrame, disk: pd.DataFrame, tag: str):
    if list(computed.columns)!=list(disk.columns):
        raise ValueError(f'{tag}: different column names/order')
    if len(computed)!=len(disk):
        raise ValueError(f'{tag}: row count differs: {len(computed)} vs {len(disk)}')
    results={}
    for col in computed.columns:
        x,y=computed[col],disk[col]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xx=x.to_numpy(dtype=float); yy=y.to_numpy(dtype=float)
            if not np.isfinite(xx).all() or not np.isfinite(yy).all():
                raise ValueError(f'{tag}: nonfinite column {col}')
            delta=np.abs(xx-yy)
            maxerr=float(delta.max()) if len(delta) else 0.
            limit=B_LIMITS.get(col,TARGET_LIMIT if col=='target_variance' else A_LIMIT)
            nfail=int((delta>limit).sum())
            results[col]={'max_abs_error':maxerr,'tolerance':limit,'n_exceeding_tolerance':nfail}
            if nfail:
                raise ValueError(f'{tag}: numeric mismatch {col}, max={maxerr:g}, count={nfail}')
        else:
            mismatches=int((x.astype(str).to_numpy()!=y.astype(str).to_numpy()).sum())
            results[col]={'nonmatching_rows':mismatches}
            if mismatches:
                raise ValueError(f'{tag}: {mismatches} mismatches in {col}')
    return results

def source_direct_checks(source:pd.DataFrame,panel:pd.DataFrame)->dict:
    """Independently recompute known targets and A features using only past days.

    Does not call frozen next_month_second_moment / past_only_features; the B
    PCA features are checked by full builder and historical 240-month audit.
    """
    data=source.loc['1994-01-01':'2025-12-31']
    dates=data.index
    vals=data.to_numpy(dtype=np.float64)
    n=0
    maxerr={}
    tests=['target_variance','own_sq_mean_20','own_sq_mean_60','own_sq_mean_250',
        'own_ewma_sq_hl40','own_downside_sq_mean_60','own_prev_month_simple_return',
        'market_ew_sq_mean_20','market_ew_sq_mean_60','size_bucket','bm_bucket']
    for month,g in panel.groupby('target_month',sort=False):
        period=pd.Period(month,freq='M')
        lo=dates.searchsorted(pd.Timestamp(period.start_time))
        hi=dates.searchsorted(pd.Timestamp(period.end_time),side='right')
        prev=period-1
        prevdates=dates[:lo].to_period('M')
        previous=vals[:lo][prevdates==prev]
        past=vals[:lo]
        target=vals[lo:hi]
        square=past*past
        ew=past.mean(axis=1)
        ws=np.exp2(-np.arange(249,-1,-1,dtype=np.float64)/40.0)
        ws=ws/ws.sum()
        ex={
            'target_variance':np.mean(target*target,axis=0),
            'own_sq_mean_20':np.mean(square[-20:],axis=0),
            'own_sq_mean_60':np.mean(square[-60:],axis=0),
            'own_sq_mean_250':np.mean(square[-250:],axis=0),
            'own_ewma_sq_hl40':np.sum(ws[:,None]*square[-250:],axis=0),
            'own_downside_sq_mean_60':np.mean(np.minimum(past[-60:],0.0)**2,axis=0),
            'own_prev_month_simple_return':np.prod(1.0+previous,axis=0)-1.0,
            'market_ew_sq_mean_20':np.full(25,np.mean(ew[-20:]**2)),
            'market_ew_sq_mean_60':np.full(25,np.mean(ew[-60:]**2)),
            'size_bucket':np.repeat(np.arange(1,6),5),
            'bm_bucket':np.tile(np.arange(1,6),5)
        }
        if len(g)!=25 or g.portfolio_order.tolist()!=list(range(25)):
            raise ValueError(f'{month}: missing/out-of-order portfolio rows')
        for key in tests:
            obs=g[key].to_numpy(dtype=float)
            diff=np.abs(obs-ex[key]); err=float(diff.max())
            maxerr[key]=max(maxerr.get(key,0.),err)
            lim=TARGET_LIMIT if key=='target_variance' else A_LIMIT
            if err>lim: raise ValueError(f'{month}: independent source check failed {key}, max={err:g}')
        n+=1
    return {'months_checked':n,'portfolio_months_checked':n*25,'max_abs_error_by_column':maxerr}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path.cwd())
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    root=args.root.expanduser().resolve(); source_zip=args.source.expanduser().resolve()
    report={'status':'FAIL','scope':'SOURCE REBUILD / INTERNAL NUMERIC PORTABILITY; NOT frozen Linux panel comparison, LINEAR approval or full reproduction',
        'source_sha256_expected':SOURCE_SHA,'frozen_panel_sha256':FROZEN_FEATURE}
    try:
        if not source_zip.is_file():raise ValueError(f'FF25 source not found: {source_zip}')
        digest=sha(source_zip)
        report['source_sha256_actual']=digest
        if digest!=SOURCE_SHA:raise ValueError('FF25 source vintage mismatch')
        ref=json.loads((root/'public_release/research_code_hashes.json').read_text())
        code_bad=[name for name,h in ref.items() if not (root/name).is_file() or sha(root/name)!=h]
        report['locked_research_code_checks']={'checked':len(ref),'mismatches':code_bad}
        if code_bad:raise ValueError('Research source/config hash mismatch, stop before FEATURE audit')
        sys.path.insert(0,str(root))
        os.chdir(root)
        from src.data.load_french import parse_official_zip
        from src.nonlinear.build_panel import make_panel,make_ab_views,audit_against_frozen_diagnostics
        from src.nonlinear.splits import assert_month_grouped
        from src.nonlinear.features import A_FEATURE_COLUMNS,B_FEATURE_COLUMNS
        base=root/'outputs/nonlinear/tables'
        paths={s:base/s for s in ['FEATURE_ML_PANEL.csv','FEATURE_FEATURES_A.csv','FEATURE_FEATURES_B.csv','FEATURE_SPLIT_METADATA.csv']}
        for k,p in paths.items():
            if not p.is_file():raise ValueError(f'Missing generated Mac file {p}')
        report['actual_files_sha256']={name:sha(path) for name,path in paths.items()}
        if sha(paths['FEATURE_SPLIT_METADATA.csv'])!='c23ffbf954b840719b82629cf49a1aafd1dc9db7d908ffa59f676ae75b7f516f':
            raise ValueError('Frozen split metadata SHA mismatch')
        official,_=parse_official_zip(source_zip)
        rebuilt,split=make_panel(official)
        got=pd.read_csv(paths['FEATURE_ML_PANEL.csv'])
        report['recomputed_panel_comparison']=compare_frames(rebuilt,got,'panel')
        report['split_comparison']=compare_frames(split,pd.read_csv(paths['FEATURE_SPLIT_METADATA.csv']),'split')
        a,b=make_ab_views(rebuilt)
        report['A_view_comparison']=compare_frames(a,pd.read_csv(paths['FEATURE_FEATURES_A.csv']),'A')
        report['B_view_comparison']=compare_frames(b,pd.read_csv(paths['FEATURE_FEATURES_B.csv']),'B')
        report['independent_source_features']=source_direct_checks(official,got)
        hist=root/'outputs/tables/factor_drift_monthly.csv'
        if not hist.is_file():raise ValueError('Earlier Stage3 historical diagnostics missing')
        report['historical_pca_diagnostic_check']=audit_against_frozen_diagnostics(got,hist)
        report['status']='PASS_SOURCE_REBUILD_NUMERIC_ONLY'
        report['warning']='No authentic original Linux frozen FEATURE panel was available. Do not claim frozen FEATURE numeric identity or bypass locked LINEAR/TREE hashes from this report alone.'
    except Exception as exc:
        report['failure']=f'{type(exc).__name__}: {exc}'
    args.out.expanduser().parent.mkdir(parents=True,exist_ok=True)
    args.out.expanduser().write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'status':report['status'],'failure':report.get('failure'),
        'report':str(args.out.expanduser()),'locked_research_code_checks':report.get('locked_research_code_checks'),
        'independent_source_features':report.get('independent_source_features'),
        'historical_pca_diagnostic_check':report.get('historical_pca_diagnostic_check')},indent=2,ensure_ascii=False))
    if report['status']!='PASS_SOURCE_REBUILD_NUMERIC_ONLY':raise SystemExit(1)

if __name__=='__main__':main()
