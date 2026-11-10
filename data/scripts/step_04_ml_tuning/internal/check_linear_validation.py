#!/usr/bin/env python3
"""Validate linear-model scores using the fixed research feature panel.

This internal helper checks source identity, feature timing, and the fixed
Ridge/HAR validation schedule. It uses a temporary output directory and does
not change model coefficients, hyperparameter grids, or reported results."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SOURCE_SHA = '820936bd308756c3f66afbb211c9a2a929fed5f8fcf6253fc8a1dfbe2f7c7276'
LINUX_PANEL_SHA = '226273727b3005fa5d63a49a7a3f350cb296f1279f6d2bdb3e634a05375c5ba2'
MAC_PANEL_SHA = '375d06b62ef151189ff32d3a81aa1cc414d1e607ebe134506f4a22ca14338fb3'
MAC_A_SHA = 'b9fef56491dc06d5e62e05215b343d355f0c7fcb5a3f4a7262dc084adcb209b8'
MAC_B_SHA = 'c9bd6b581ca86adb5df73c47eb7c47e5ece4a368396474619ddf7c54bc2cbb9e'
SPLIT_SHA = 'c23ffbf954b840719b82629cf49a1aafd1dc9db7d908ffa59f676ae75b7f516f'
REL = 'outputs/nonlinear/tables/'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path.cwd())
    ap.add_argument('--source', type=Path, required=True, help='frozen official FF25 ZIP (remains local)')
    ap.add_argument('--feature-audit', type=Path, required=True, help='BC_FEATURE_Source_Audit.json')
    ap.add_argument('--out', type=Path, required=True, help='JSON report destination')
    a = ap.parse_args()
    root = a.root.expanduser().resolve()
    source = a.source.expanduser().resolve()
    out = a.out.expanduser().resolve()
    report = {'status': 'FAIL', 'mode': 'LINEAR_NUMERIC_DIAGNOSTIC_ONLY',
              'message': 'No research source, frozen configs, source inventory or GitHub state is modified.'}
    try:
        if digest(source) != SOURCE_SHA:
            raise ValueError('FF25 ZIP is not the frozen source vintage')
        audit = json.loads(a.feature_audit.expanduser().read_text())
        if audit.get('status') != 'PASS_SOURCE_REBUILD_NUMERIC_ONLY':
            raise ValueError('Independent-source FEATURE audit must pass first')
        if audit.get('source_sha256_actual') != SOURCE_SHA:
            raise ValueError('FEATURE audit used different FF25 source')
        if audit.get('frozen_panel_sha256') != LINUX_PANEL_SHA:
            raise ValueError('FEATURE audit does not preserve frozen reference')
        if audit.get('locked_research_code_checks') != {'checked': 69, 'mismatches': []}:
            raise ValueError('FEATURE audit code freeze did not pass 69 checks')
        for key in ['recomputed_panel_comparison','split_comparison','A_view_comparison','B_view_comparison']:
            items = audit.get(key, {})
            if not items or any(v.get('n_exceeding_tolerance',0) or v.get('nonmatching_rows',0) for v in items.values()):
                raise ValueError('FEATURE audit contained an unverified or mismatched row: '+key)
        paths = audit['actual_files_sha256']
        if set(paths) != {'FEATURE_ML_PANEL.csv','FEATURE_FEATURES_A.csv','FEATURE_FEATURES_B.csv','FEATURE_SPLIT_METADATA.csv'} or paths['FEATURE_SPLIT_METADATA.csv'] != SPLIT_SHA:
            raise ValueError('Unaudited or unexpected source panel columns/versions')
        got = {name:digest(root/REL/name) for name in paths}
        if got != paths:
            raise ValueError('Mac FEATURE files changed since successful source audit: '+repr(got))
        hashes = json.loads((root/'public_release/research_code_hashes.json').read_text())
        if len(hashes) != 69 or any(not (root/rel).is_file() or digest(root/rel) != sha for rel,sha in hashes.items()):
            raise ValueError('Frozen research source/config checksum mismatch')
        cfg_path = root/'configs/nonlinear/LINEAR_MODEL_CONFIGS.json'
        original = json.loads(cfg_path.read_text())
        if original.get('data_source_sha256') != LINUX_PANEL_SHA:
            raise ValueError('Configured LINEAR feature-panel reference SHA256 differs')
        import pandas as pd
        import numpy as np
        import sklearn
        if sklearn.__version__ != '1.8.0':
            raise RuntimeError('Expected scikit-learn 1.8.0, observed '+sklearn.__version__)
        original_reference = pd.read_csv(root/'outputs/nonlinear/tables/LINEAR_VALIDATION_CANDIDATE_SCORES.csv')
        if len(original_reference) != 10 or original_reference.candidate.nunique() != 10:
            raise ValueError('Expected 10 distinct frozen candidate score records')
        with tempfile.TemporaryDirectory(prefix='bc_linear_models_mac_numeric_') as tmp:
            t = Path(tmp)
            local = dict(original)
            # Only the input-content identity in an EPHEMERAL configuration is replaced.
            # Keep the configured model and method files untouched; adjust input identity only in this temporary check.
            local['data_source_sha256'] = paths['FEATURE_ML_PANEL.csv']
            patch = t/'LINEAR_MAC_SHA_DIAGNOSTIC_ONLY.json'
            patch.write_text(json.dumps(local, indent=2)+'\n')
            env = dict(os.environ)
            env.update({'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
            cmd = [sys.executable,'-m','src.nonlinear.linear_models.baselines',
                   '--panel',str(root/REL/'FEATURE_ML_PANEL.csv'),
                   '--config',str(patch),'--out',str(t/'out')]
            completed = subprocess.run(cmd, cwd=root, env=env, text=True,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            report['linear_models_process_exit_code'] = completed.returncode
            report['linear_models_stdout_tail'] = completed.stdout[-5000:]
            if completed.returncode:
                raise RuntimeError('Frozen LINEAR implementation failed; see linear_models_stdout_tail')
            actual = pd.read_csv(t/'out/tables/LINEAR_VALIDATION_CANDIDATE_SCORES.csv')
            if list(original_reference.columns) != list(actual.columns):
                raise ValueError('LINEAR result columns changed')
            if len(actual) != 10 or set(actual.candidate) != set(original_reference.candidate):
                raise ValueError('Candidate set changed')
            old=original_reference.set_index('candidate').sort_index()
            new=actual.set_index('candidate').sort_index()
            errors={}
            count_diff={}
            for field in old.columns:
                x,y=old[field],new[field]
                if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
                    if not x.isna().equals(y.isna()):
                        raise ValueError('Missingness changed: '+field)
                    valid = x.notna()
                    delta = (x[valid].astype(float)-y[valid].astype(float)).abs()
                    err = float(delta.max()) if len(delta) else 0.0
                    lim = 1e-10 if field == 'qlike_month_equal' else 1e-11
                    if field in ('n_validation_months','n_clipped','n_raw_nonpositive','n_forecast_rows'):
                        lim = 0.0
                    errors[field] = {'max_abs_error':err,'tolerance':lim}
                    if err > lim:
                        raise ValueError(f'LINEAR frozen scores differ in {field}: {err} > {lim}')
                else:
                    diffs = int((x.fillna('') != y.fillna('')).sum())
                    count_diff[field] = diffs
                    if diffs: raise ValueError('LINEAR text field changed: '+field)
            summary = json.loads((t/'out/audit/LINEAR_RUN_SUMMARY.json').read_text())
            if summary['n_validation_predictions_total'] != 18000 or summary['n_validation_months'] != 72:
                raise ValueError('LINEAR forecast count or time window changed')
            if summary['selected_har_ridge_alpha'] != 0.1 or summary['selected_ridge_fulla_alpha'] != 10.0:
                raise ValueError('LINEAR selected alpha changed')
            if summary['n_clipped_total_across_10_candidates'] != 0:
                raise ValueError('LINEAR validation clipping changed')
            report['linear_models_result'] = {'rows':len(actual),'forecast_rows':summary['n_validation_predictions_total'],
                'validation_months':72,'selected_har_ridge_alpha':summary['selected_har_ridge_alpha'],
                'selected_ridge_fulla_alpha':summary['selected_ridge_fulla_alpha'],
                'linear_models_candidate_max_differences':errors, 'categorical_differences':count_diff,
                'comparison':'Regenerated linear validation scores compared with fixed reference scores; evaluation-period outcomes were not used for model selection'}
        report['status'] = 'PASS_LINEAR_MAC_NUMERIC_DIAGNOSTIC_ONLY'
        report['not_proven'] = ['Bytewise identity with separately archived feature-panel data', 'Downstream prediction, portfolio, and explanation results from this step alone',
                                'Complete paper reproduction from this step alone', 'Untouched prospective validation']
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'status':report['status'],'report':str(out),
                      'error':report.get('error'),'linear_models_result':report.get('linear_models_result')},indent=2,ensure_ascii=False))
    if report['status'] != 'PASS_LINEAR_MAC_NUMERIC_DIAGNOSTIC_ONLY':
        raise SystemExit(1)

if __name__ == '__main__': main()
