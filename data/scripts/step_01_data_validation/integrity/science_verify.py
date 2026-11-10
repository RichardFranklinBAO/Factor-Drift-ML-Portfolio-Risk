"""Strict checks of reproduced outputs vs independently approved SHA256.
No privately held RISK/EXPLAIN archival ZIP is needed. Only the small reference-hash
manifest is distributed; training labels, daily predictions and data are not.
"""
from pathlib import Path
import hashlib,json,csv
ROOT=Path(__file__).resolve().parents[1]
REF=ROOT/'reproducibility/scientific_output_sha256.json'
LOGS={'outputs/nonlinear/audit/LINEAR_ANNUAL_REFIT_LOG.csv',
      'outputs/nonlinear/audit/TREE_ANNUAL_FIT_LOG.csv',
      'outputs/nonlinear/audit/FORECAST_ANNUAL_REFIT_LOG.csv'}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def normalized_log(path):
    with path.open(newline='') as f:
        rd=csv.DictReader(f); assert rd.fieldnames and rd.fieldnames.count('fit_seconds')==1
        keep=[x for x in rd.fieldnames if x!='fit_seconds']
        rows=[{k:r[k] for k in keep} for r in rd]
    return {'columns':keep,'records':rows}
def logical_hash(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def audit():
    ref=json.loads(REF.read_text());checks={}; mismatches=[]
    for rel,expected in ref['excluded_scientific_file_sha256'].items():
        path=ROOT/rel
        if not path.is_file() or sha(path)!=expected:
            mismatches.append(rel)
        checks[rel]='PASS' if rel not in mismatches else 'FAIL'
    for rel,record in ref['runtime_logs_without_fit_seconds'].items():
        path=ROOT/rel
        if not path.is_file() or logical_hash(normalized_log(path))!=record:
            mismatches.append(rel)
    # Explicitly re-assert scientific terms that can otherwise be hidden by means.
    import pandas as pd
    df=pd.read_csv(ROOT/'outputs/nonlinear/forecasts/FORECAST_MARGINAL_FORECASTS_2018_2025.csv')
    assert len(df)==28800 and df.was_clipped.sum()==7 and df.target_month.max()=='2025-12'
    cov=ROOT/'outputs/nonlinear/forecasts/FORECAST_COVARIANCE_MATRICES_2018_2025.npy'
    import numpy as np
    assert np.load(cov,mmap_mode='r',allow_pickle=False).shape==(1152,25,25)
    summary=pd.read_csv(ROOT/'outputs/nonlinear/risk_evaluation/RISK_25D_MODEL_COMPARISON.csv')
    assert len(summary)==14
    result={'status':'PASS' if not mismatches else 'FAIL',
            'strict_excluded_output_files_checked':len(checks),
            'runtime_only_logs_checked':len(ref['runtime_logs_without_fit_seconds']),
            'mismatches':mismatches,'reference':'Frozen original paper scientific output hashes',
            'no_private_RISK_EXPLAIN_ZIP_needed':True}
    print(json.dumps(result,indent=2))
    if mismatches:raise SystemExit(1)
    return result
if __name__=='__main__':audit()
