#!/usr/bin/env python3
"""Read-only TREE Mac numerical diagnostics v2: report every scoring difference.

Runs the frozen LINEAR and TREE implementations in an isolated temporary output tree.
Only a SHA256 *input identity* field is adjusted in temporary config copies to
match a separately audited Mac FEATURE panel; no scientific settings are changed.
Preserves unsuccessful TREE outputs in a private local archive when requested.
Does NOT approve TREE when numerical scores disagree with frozen comparators.
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, subprocess, sys, tempfile, zipfile
from pathlib import Path

SOURCE_SHA = '820936bd308756c3f66afbb211c9a2a929fed5f8fcf6253fc8a1dfbe2f7c7276'
LINUX_FEATURE_SHA = '226273727b3005fa5d63a49a7a3f350cb296f1279f6d2bdb3e634a05375c5ba2'
MAC_FEATURE_SHA = '375d06b62ef151189ff32d3a81aa1cc414d1e607ebe134506f4a22ca14338fb3'
EXPECTED_FEATURE = {
    'FEATURE_ML_PANEL.csv':MAC_FEATURE_SHA,
    'FEATURE_FEATURES_A.csv':'b9fef56491dc06d5e62e05215b343d355f0c7fcb5a3f4a7262dc084adcb209b8',
    'FEATURE_FEATURES_B.csv':'c9bd6b581ca86adb5df73c47eb7c47e5ece4a368396474619ddf7c54bc2cbb9e',
    'FEATURE_SPLIT_METADATA.csv':'c23ffbf954b840719b82629cf49a1aafd1dc9db7d908ffa59f676ae75b7f516f'
}

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as fh:
        for block in iter(lambda:fh.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def check(cond,msg):
    if not cond: raise ValueError(msg)

def check_audits(root,source,feature,linear_models):
    check(source.is_file() and digest(source)==SOURCE_SHA,'FF25 original ZIP wrong/missing')
    a=json.loads(feature.read_text()); b=json.loads(linear_models.read_text())
    check(a.get('status')=='PASS_SOURCE_REBUILD_NUMERIC_ONLY','FEATURE source numerical audit did not pass')
    check(a.get('source_sha256_actual')==SOURCE_SHA,'FEATURE audit source SHA differs')
    check(a.get('frozen_panel_sha256')==LINUX_FEATURE_SHA,'FEATURE audit historical anchor differs')
    check(a.get('locked_research_code_checks')=={'checked':69,'mismatches':[]},'FEATURE research code audit did not pass')
    for field in ('recomputed_panel_comparison','split_comparison','A_view_comparison','B_view_comparison'):
        items=a.get(field,{})
        check(bool(items) and all(not x.get('nonmatching_rows',0) and not x.get('n_exceeding_tolerance',0) for x in items.values()),'FEATURE row errors: '+field)
    check(b.get('status')=='PASS_LINEAR_MAC_NUMERIC_DIAGNOSTIC_ONLY','LINEAR Mac numerical diagnostic did not pass')
    check(b.get('linear_models_process_exit_code')==0,'LINEAR Mac run failed')
    r=b.get('linear_models_result',{})
    check(r.get('forecast_rows')==18000 and r.get('rows')==10 and r.get('validation_months')==72,'LINEAR validation output count differs')
    check(r.get('selected_har_ridge_alpha')==0.1 and r.get('selected_ridge_fulla_alpha')==10.0,'LINEAR alpha selection changed')
    for x in r.get('linear_models_candidate_max_differences',{}).values():
        check(x['max_abs_error']<=x['tolerance'],'LINEAR candidate comparison exceeded tolerance')
    hashes=json.loads((root/'public_release/research_code_hashes.json').read_text())
    check(len(hashes)==69,'Missing/changed frozen-source hash inventory')
    bad=[path for path,sha in hashes.items() if not (root/path).is_file() or digest(root/path)!=sha]
    check(not bad, 'Research source or config modified: '+repr(bad[:8]))
    table=root/'outputs/nonlinear/tables'
    actual={name:digest(table/name) for name in EXPECTED_FEATURE}
    check(actual==a.get('actual_files_sha256') and actual['FEATURE_SPLIT_METADATA.csv']==EXPECTED_FEATURE['FEATURE_SPLIT_METADATA.csv'],
          'Mac FEATURE differs from independently audited source rebuild: '+repr(actual))
    p3=json.loads((root/'configs/nonlinear/LINEAR_MODEL_CONFIGS.json').read_text())
    p4=json.loads((root/'configs/nonlinear/TREE_MODEL_PROTOCOL.json').read_text())
    check(p3.get('data_source_sha256')==LINUX_FEATURE_SHA,'Original LINEAR frozen identity changed')
    check(p4.get('source_panel_sha256')==LINUX_FEATURE_SHA,'Original TREE frozen identity changed')
    check(p4.get('n_A_candidates')==12 and p4.get('n_B_models')==3 and p4.get('prediction_floor')==1e-10, 'TREE original protocol changed')
    return p3,p4

def run_cmd(root,cmd,log,env):
    with log.open('a',encoding='utf8') as fh:
        fh.write('COMMAND: '+ ' '.join(str(x) for x in cmd)+'\n');fh.flush()
        proc=subprocess.run(cmd,cwd=root,env=env,stdout=fh,stderr=subprocess.STDOUT,check=False)
        fh.write(f'EXIT: {proc.returncode}\n');fh.flush()
    check(proc.returncode==0,'Subprocess failed; see local full log: '+' '.join(cmd))

def numeric_compare(actual,original,keys,fields=None):
    """Align by unique candidate key, audit all metrics, never hide the first mismatch.

    Structural/identity mismatches still raise. Numerical threshold exceedances are
    recorded, not ignored. They cause a non-PASS status at the end.
    """
    import pandas as pd
    check(set(actual.columns)==set(original.columns),'Columns changed')
    check(len(actual)==len(original),'Row counts changed')
    check(not actual.duplicated(keys).any() and not original.duplicated(keys).any(),'Duplicate comparison keys')
    a=actual.set_index(keys).sort_index(); b=original.set_index(keys).sort_index()
    check(a.index.equals(b.index),'Result keys changed')
    fields=fields or list(b.columns)
    metrics={}
    deviations=[]
    for col in fields:
        x,y=a[col],b[col]
        check(x.isna().equals(y.isna()),'NA difference: '+col)
        if pd.api.types.is_numeric_dtype(y) and pd.api.types.is_numeric_dtype(x):
            left=x.astype(float);right=y.astype(float)
            differences=(left-right).abs().dropna()
            tolerance=1e-7 if 'qlike' in col.lower() else 1e-11
            if col.startswith('n_') or col in ('validation_months','months','clip_fraction'):
                tolerance=0.0
            maxerr=float(differences.max()) if len(differences) else 0.0
            worst_index=differences.idxmax() if len(differences) else None
            worst={}
            if worst_index is not None:
                record=worst_index if isinstance(worst_index,tuple) else (worst_index,)
                worst=dict(zip(keys,[str(z) for z in record]))
                worst.update(actual=float(left.loc[worst_index]), frozen=float(right.loc[worst_index]),
                             signed_difference=float(left.loc[worst_index]-right.loc[worst_index]))
            exceeded=differences[differences>tolerance]
            metrics[col]={'max_abs_error':maxerr,'tolerance':tolerance,'n_exceeding_tolerance':int(len(exceeded)),'worst':worst}
            for row_idx,difference in exceeded.items():
                record=row_idx if isinstance(row_idx,tuple) else (row_idx,)
                entry={'column':col,**dict(zip(keys,[str(z) for z in record])),
                       'actual':float(left.loc[row_idx]),'historical':float(right.loc[row_idx]),
                       'signed_difference':float(left.loc[row_idx]-right.loc[row_idx]),
                       'abs_difference':float(difference),'tolerance':tolerance}
                deviations.append(entry)
        else:
            xstr=x.fillna('').astype(str);ystr=y.fillna('').astype(str)
            wrong=xstr.ne(ystr)
            metrics[col]={'changed_rows':int(wrong.sum())}
            for row_idx in xstr[wrong].index:
                record=row_idx if isinstance(row_idx,tuple) else (row_idx,)
                deviations.append({'column':col,**dict(zip(keys,[str(z) for z in record])),
                                   'actual':str(xstr.loc[row_idx]),'historical':str(ystr.loc[row_idx])})
    deviations.sort(key=lambda e:e.get('abs_difference',0),reverse=True)
    return metrics,deviations

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path,help='Mac extracted 235-file research root')
    p.add_argument('--source',required=True,type=Path,help='Official frozen FF25 ZIP (kept local)')
    p.add_argument('--feature-audit',required=True,type=Path,help='Passed BC_FEATURE_Source_Audit.json')
    p.add_argument('--linear_models-gate',required=True,type=Path,help='Passed BC_LINEAR_Mac_Gate_Report.json')
    p.add_argument('--out',required=True,type=Path,help='Summary JSON path OUTSIDE GitHub directory')
    p.add_argument('--log',required=True,type=Path,help='Execution log path OUTSIDE GitHub directory')
    p.add_argument('--save-private-results',type=Path,default=None,help='Optional private LINEAR/TREE output ZIP for later continuation; NEVER publish')
    a=p.parse_args(); root=a.root.expanduser().resolve();out=a.out.expanduser().resolve();log=a.log.expanduser().resolve()
    report={'status':'FAIL','mode':'TREE_MAC_NUMERIC_DIAGNOSTIC_ONLY','scope':'LINEAR + TREE validation only (2012-2017), no 2018+ model scoring, no 2026 data','original_configs_modified':False,'github_modified':False,'not_proven':['FORECAST-REPORT and full paper reproduction','historical Linux bytewise panel identity','Mac official full rebuild']}
    try:
        check(out.parent!=root and not root in out.parents,'Report must be outside project checkout')
        check(log.parent!=root and not root in log.parents,'Log must be outside project checkout')
        archive=a.save_private_results.expanduser().resolve() if a.save_private_results else None
        if archive:check(not root in archive.parents,'Private ZIP must stay outside project checkout')
        out.parent.mkdir(parents=True,exist_ok=True);log.parent.mkdir(parents=True,exist_ok=True)
        log.write_text('TREE Mac numerical diagnostic, no GitHub writes, no original scientific-config edits\n')
        cfg3,cfg4=check_audits(root,a.source.expanduser().resolve(),a.feature_audit.expanduser().resolve(),a.linear_models_gate.expanduser().resolve())
        import sklearn,xgboost,pandas as pd
        check(platform.python_version_tuple()[:2]==('3','13'),'Use Python 3.13 venv')
        check(sklearn.__version__=='1.8.0' and xgboost.__version__=='3.1.3','Pinned ML versions differ')
        panel=root/'outputs/nonlinear/tables/FEATURE_ML_PANEL.csv'
        orig_config_sha={'linear_models':digest(root/'configs/nonlinear/LINEAR_MODEL_CONFIGS.json'),'tree_models':digest(root/'configs/nonlinear/TREE_MODEL_PROTOCOL.json')}
        with tempfile.TemporaryDirectory(prefix='bc_tree_models_mac_validation_') as temp:
            t=Path(temp)
            z3=dict(cfg3);z4=dict(cfg4)
            z3['data_source_sha256']=digest(panel)
            z4['source_panel_sha256']=digest(panel)
            temp3=t/'LINEAR_INPUT_IDENTITY_ONLY.json';temp4=t/'TREE_INPUT_IDENTITY_ONLY.json'
            temp3.write_text(json.dumps(z3,indent=2)+'\n');temp4.write_text(json.dumps(z4,indent=2)+'\n')
            temp_linear=t/'linear_models';temp_tree=t/'tree_models'
            env=dict(os.environ)
            env.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
            # Original scientific implementations run unchanged; temporary outputs deleted on exit.
            run_cmd(root,[sys.executable,'-m','src.nonlinear.linear_models.baselines','--panel',str(panel),'--config',str(temp3),'--out',str(temp_linear)],log,env)
            linear_modelsref=pd.read_csv(root/'outputs/nonlinear/tables/LINEAR_VALIDATION_CANDIDATE_SCORES.csv')
            linear_modelsnow=pd.read_csv(temp_linear/'tables/LINEAR_VALIDATION_CANDIDATE_SCORES.csv')
            linear_models_metrics,linear_models_deviations=numeric_compare(linear_modelsnow,linear_modelsref,['candidate'])
            report['linear_models_score_max_error']=linear_models_metrics
            check(not linear_models_deviations, 'LINEAR validation comparison now differs; cannot diagnose TREE safely')
            run_cmd(root,[sys.executable,'-m','src.nonlinear.tree_models.models','--panel',str(panel),'--config',str(temp4),'--linear_models',str(temp_linear/'forecasts/LINEAR_VALIDATION_ALL_CANDIDATES.csv'),'--out',str(temp_tree)],log,env)
            reference=root/'outputs/nonlinear/tables'
            comparisons=[('TREE_VALIDATION_A_CANDIDATE_SCORES.csv',['family','featureset','candidate']),
                         ('TREE_VALIDATION_B_SCORES.csv',['family','featureset','candidate'])]
            details={}; all_deviations=[]
            for name,keys in comparisons:
                metric, deviations=numeric_compare(pd.read_csv(temp_tree/'tables'/name),pd.read_csv(reference/name),keys)
                details[name]=metric
                all_deviations.extend([{'table':name,**item} for item in deviations])
            all_deviations.sort(key=lambda x:x.get('abs_difference',0),reverse=True)
            report['tree_models_score_comparison']=details
            report['tree_models_score_deviations']=all_deviations
            report['tree_models_deviation_count']=len(all_deviations)
            sel=pd.read_csv(temp_tree/'tables/TREE_SELECTED_HYPERPARAMETERS.csv')
            expected=json.loads((root/'configs/nonlinear/FORECAST_PROTOCOL_LOCK.json').read_text())['TREE_selected_A_hyperparameters']
            got={r.family:json.loads(r.hyperparameters_json) for r in sel.itertuples()}
            check(got==expected, 'TREE selected hyperparameters differ from frozen FORECAST specification')
            summary=json.loads((temp_tree/'audit/TREE_RUN_SUMMARY.json').read_text())
            check(summary.get('status')=='PASS','TREE source run does not report PASS')
            check(summary.get('validation_months')==72 and summary.get('n_historical_rows_read')==5400,'TREE used incorrect time window')
            check(summary.get('n_A_candidates')==12 and summary.get('n_A_candidate_predictions')==21600,'TREE A grid altered')
            check(summary.get('n_selected_AB_predictions')==10800,'TREE B prediction count altered')
            check(summary.get('2018_2025_ML_scoring_performed') is False and summary.get('2026_outcomes_loaded') is False,'Test outcomes leaked')
            check(digest(root/'configs/nonlinear/LINEAR_MODEL_CONFIGS.json')==orig_config_sha['linear_models'] and digest(root/'configs/nonlinear/TREE_MODEL_PROTOCOL.json')==orig_config_sha['tree_models'],'Frozen original configs were modified during run')
            if archive:
                archive.parent.mkdir(parents=True,exist_ok=True)
                with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as zf:
                    zf.writestr('PRIVATE_DO_NOT_PUBLISH.txt','Generated FF25-derived LINEAR/TREE forecasts. Keep locally; never commit or publish.\n')
                    for base,name in ((temp_linear,'linear_models'),(temp_tree,'tree_models')):
                        for f in sorted(base.rglob('*')):
                            if f.is_file():zf.write(f,arcname=name+'/'+f.relative_to(base).as_posix())
                report['private_output_archive']={'path':str(archive),'sha256':digest(archive),'warning':'PRIVATE derived forecasts: keep local, do not upload to public GitHub'}
            report.update(status=('PASS_TREE_MAC_NUMERIC_DIAGNOSTIC_ONLY' if not all_deviations else 'REVISE_TREE_MAC_SCORE_DEVIATION'),selected_hyperparameters=got,
                         summary={k:summary.get(k) for k in ('n_A_candidates','n_A_candidate_predictions','n_selected_AB_predictions','n_annual_fits','n_A_clips','n_selected_B_clips','validation_months','2018_2025_ML_scoring_performed','2026_outcomes_loaded')},
                         version={'python':platform.python_version(),'sklearn':sklearn.__version__,'xgboost':xgboost.__version__})
    except Exception as exc:
        report['error']=f'{type(exc).__name__}: {exc}'
        if log.exists():report['log_tail']=log.read_text(errors='replace')[-3500:]
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'status':report['status'],'report':str(out),'log':str(log),'error':report.get('error'),'summary':report.get('summary')},indent=2,ensure_ascii=False))
    if report['status']!='PASS_TREE_MAC_NUMERIC_DIAGNOSTIC_ONLY':raise SystemExit(1)

if __name__=='__main__':main()
