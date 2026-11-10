#!/usr/bin/env python3
"""Project B+C — native macOS FORECAST continuation, no Docker and no GitHub writes.

Purpose: continue AFTER accepted and explicitly disclosed XGBoost Mac/Linux validation
score differences. Runs ORIGINAL src.nonlinear.forecasting.construct source code with a TEMP
copy of FORECAST lock that changes only hashed input identities (Mac panel / freshly
produced LINEAR and TREE selected-parameter CSV byte hashes). No hyperparameter tuning,
model logic edits, source config edits, outcome scoring, or 2026 data ingestion.

Produces PRIVATE 2018–2025 FF25-derived forecasts and matrices outside the GitHub
checkout. This is a macOS-local research replication, not frozen Linux identity.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from datetime import datetime, timezone

SOURCE_SHA = '820936bd308756c3f66afbb211c9a2a929fed5f8fcf6253fc8a1dfbe2f7c7276'
ORIGINAL_FEATURE_SHA = '226273727b3005fa5d63a49a7a3f350cb296f1279f6d2bdb3e634a05375c5ba2'
MAC_FEATURE_SHA = '375d06b62ef151189ff32d3a81aa1cc414d1e607ebe134506f4a22ca14338fb3'
EXPECTED_PARAMS = {
    'RF':{'max_depth':5,'min_samples_leaf':25},
    'HistGB':{'l2_regularization':0,'max_leaf_nodes':7},
    'XGB':{'max_depth':3,'min_child_weight':50},
}


def digest(file):
    h = hashlib.sha256()
    with open(file,'rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def run_original(root, command, logfile):
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
    with logfile.open('a',encoding='utf-8') as log:
        log.write('COMMAND: '+ ' '.join(map(str,command))+'\n')
        log.flush()
        proc = subprocess.Popen(command,cwd=root,env=env,stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        code = proc.wait()
        log.write(f'EXIT_CODE={code}\n')
    require(code==0, f'Original FORECAST computation failed (exit={code}); inspect {logfile}')


def verify_inputs(root,source,feature_audit,linear_models_gate,tree_models_report,private_zip):
    require(root.is_dir() and (root/'src/nonlinear/forecasting/construct.py').is_file(), 'Wrong project directory')
    require(source.is_file() and digest(source)==SOURCE_SHA, 'Original FF25 ZIP missing or wrong vintage')
    a,b,c = map(read_json,(feature_audit,linear_models_gate,tree_models_report))
    require(a.get('status')=='PASS_SOURCE_REBUILD_NUMERIC_ONLY', 'FEATURE source audit did not pass')
    require(a.get('source_sha256_actual')==SOURCE_SHA, 'FEATURE source ZIP mismatch')
    require(a.get('locked_research_code_checks')=={'checked':69,'mismatches':[]}, 'FEATURE source audit not frozen')
    require(a.get('frozen_panel_sha256')==ORIGINAL_FEATURE_SHA, 'Unexpected frozen Linux FEATURE anchor')
    for section in ('recomputed_panel_comparison','split_comparison','A_view_comparison','B_view_comparison'):
        records=a.get(section,{})
        require(records and all(not item.get('nonmatching_rows',0) and not item.get('n_exceeding_tolerance',0)
                               for item in records.values()), 'FEATURE recomputation numeric check failed: '+section)
    require(b.get('status')=='PASS_LINEAR_MAC_NUMERIC_DIAGNOSTIC_ONLY', 'LINEAR Mac numeric diagnostic not PASS')
    require(b.get('linear_models_process_exit_code')==0 and b.get('linear_models_result',{}).get('forecast_rows')==18000,
            'LINEAR validation run incomplete')
    require(c.get('status') in {'REVISE_TREE_MAC_SCORE_DEVIATION','PASS_TREE_MAC_NUMERIC_DIAGNOSTIC_ONLY'},
            'TREE not independently validated')
    require(c.get('summary',{}).get('validation_months')==72 and c.get('summary',{}).get('2018_2025_ML_scoring_performed') is False,
            'TREE validation window invalid')
    require(c.get('selected_hyperparameters')==EXPECTED_PARAMS, 'TREE selected parameter choice changed')
    deviations=c.get('tree_models_score_deviations',[])
    require((c.get('status')=='PASS_TREE_MAC_NUMERIC_DIAGNOSTIC_ONLY' and not deviations) or
            (c.get('status')=='REVISE_TREE_MAC_SCORE_DEVIATION' and deviations and
             all(d.get('family')=='XGB' for d in deviations)),
            'TREE divergence outside validated XGBoost-only platform scope')
    require(private_zip.is_file(), 'LINEAR/TREE private output ZIP missing')
    expect_zip=c.get('private_output_archive',{}).get('sha256')
    require(expect_zip is not None and digest(private_zip)==expect_zip,
            'LINEAR/TREE private archive differs from audited TREE run')
    inventory=read_json(root/'public_release/research_code_hashes.json')
    require(len(inventory)==69, 'Expected 69 tracked source/config hashes')
    bad=[p for p,sha in inventory.items() if not (root/p).is_file() or digest(root/p)!=sha]
    require(not bad, 'Frozen research code/config was edited: '+str(bad[:5]))
    panel=root/'outputs/nonlinear/tables/FEATURE_ML_PANEL.csv'
    require(panel.is_file() and digest(panel)==a.get('actual_files_sha256',{}).get('FEATURE_ML_PANEL.csv'),
            'Mac FEATURE panel differs from independently audited source rebuild')
    oldlock=read_json(root/'configs/nonlinear/FORECAST_PROTOCOL_LOCK.json')
    require(oldlock.get('FEATURE_panel_sha256')==ORIGINAL_FEATURE_SHA, 'Original FORECAST protocol already modified')
    require(oldlock['TREE_selected_A_hyperparameters']==EXPECTED_PARAMS, 'Frozen FORECAST hyperparameters changed')
    require(oldlock['official_ff25_zip_sha256']==SOURCE_SHA, 'Original FORECAST FF25 SHA invalid')
    require(oldlock['floor']==1e-10 and oldlock['forecast_months']==['2018-01','2025-12'],
            'Frozen forecast time/floor altered')
    require(oldlock['ridge_alpha']=={'HAR_Ridge':0.1,'Ridge_FullA':10.0},
            'Frozen Ridge tuning changed')
    import platform, sklearn, xgboost, numpy as np, pandas as pd
    require(platform.python_version_tuple()[:2]==('3','13'), 'Activate project Python 3.13 .venv')
    require(sklearn.__version__=='1.8.0' and xgboost.__version__=='3.1.3',
            'Wrong scikit-learn / XGBoost versions')
    require(pd.__version__=='2.2.3' and np.__version__=='2.3.5',
            'Wrong pandas / numpy versions')
    return oldlock, {'feature_sha':digest(panel), 'private_zip_sha':expect_zip,
                     'tree_models_diff_count':len(deviations), 'tree_models_largest_qlike_deviation':
                     max(abs(d['signed_difference']) for d in deviations if d['column']=='qlike_month_equal')}


def extract_selected(private_zip,input_dir,lock):
    linear_modelsentry='linear_models/tables/LINEAR_SELECTED_PARAMETERS.csv'
    tree_modelsentry='tree_models/tables/TREE_SELECTED_HYPERPARAMETERS.csv'
    import pandas as pd
    with zipfile.ZipFile(private_zip) as z:
        names=z.namelist()
        require(len(names)==len(set(names)), 'Duplicate private ZIP entries')
        require(linear_modelsentry in names and tree_modelsentry in names,
                'Private LINEAR/TREE archive lacks selected parameter tables')
        linear_models=input_dir/'LINEAR_SELECTED_PARAMETERS.csv'
        tree_models=input_dir/'TREE_SELECTED_HYPERPARAMETERS.csv'
        linear_models.write_bytes(z.read(linear_modelsentry)); tree_models.write_bytes(z.read(tree_modelsentry))
    linear_modelsdata=pd.read_csv(linear_models)
    require(linear_modelsdata.set_index('model').selected_alpha.to_dict()==lock['ridge_alpha'],
            'Ridge selection changed')
    tree_modelsdata=pd.read_csv(tree_models)
    require(tree_modelsdata.family.nunique()==3 and len(tree_modelsdata)==3 and
            {r.family:json.loads(r.hyperparameters_json) for r in tree_modelsdata.itertuples()}==EXPECTED_PARAMS,
            'TREE selection differs from frozen methods')
    # The research hyperparameters are already checked semantically above.
    # A renamed CSV changes its byte hash even when every selected value is
    # identical; the exact new bytes are bound into the ephemeral run lock.
    # Do NOT compare renamed CSVs against obsolete publication-file hashes.
    return linear_models,tree_models



def make_ephemeral_forecast_lock(original, root, panel, linear_selected, tree_selected):
    """Bind five current files into a temporary SHA-verified forecast protocol.

    The source protocol remains unchanged. This adapter is necessary because
    renaming model configs and CSVs changes byte hashes, even when all numeric
    hyperparameters are identical. The unchanged scientific implementation
    checks ALL five current digests before fitting any forecasting model.
    """
    bindings = {
        'FEATURE_panel_sha256': panel,
        'LINEAR_config_sha256': root / 'configs/nonlinear/LINEAR_MODEL_CONFIGS.json',
        'TREE_config_sha256': root / 'configs/nonlinear/TREE_MODEL_PROTOCOL.json',
        'LINEAR_selected_parameters_sha256': linear_selected,
        'TREE_selected_parameters_sha256': tree_selected,
    }
    current = dict(original)
    differences = {}
    for field, file in bindings.items():
        require(file.is_file(), 'Required current FORECAST input not found: '+str(file))
        actual = digest(file)
        before = original.get(field)
        if before != actual:
            differences[field] = {'source_protocol':before,'current_run':actual}
        current[field] = actual
    require(len(bindings)==5, 'Incomplete FORECAST input lock binding')
    return current, differences


def audit_forecasting(outdir,summary):
    import numpy as np,pandas as pd
    base=outdir/'forecasts';au=outdir/'audit'
    pred=pd.read_csv(base/'FORECAST_MARGINAL_FORECASTS_2018_2025.csv')
    expected={'Persistence','Rolling250','EWMA40','HAR_OLS','HAR_Ridge','Ridge_FullA',
              'RF-A','RF-B','HistGB-A','HistGB-B','XGB-A','XGB-B'}
    require(len(pred)==28800 and set(pred.model)==expected, 'Wrong 12-model forecast rows')
    require(pred.target_month.nunique()==96 and pred.target_month.min()=='2018-01' and
            pred.target_month.max()=='2025-12', 'Wrong 2018–2025 test period')
    require(not pred.duplicated(['model','target_month','portfolio_order']).any(), 'Forecast keys duplicated')
    require(pred.groupby(['model','target_month']).size().eq(25).all(), 'Forecast group not 25 portfolios')
    require(not set(pred.columns).intersection({'target_variance','qlike','realized_return','squared_error'}),
            'Test outcomes appeared in FORECAST forecast output')
    require((pred.decision_date < pred.target_first_day).all(), 'Look-ahead forecast date')
    require(np.isfinite(pred.prediction_variance.to_numpy(float)).all() and
            pred.prediction_variance.ge(1e-10-1e-20).all(), 'Forecast floor/finite check failed')
    fit=pd.read_csv(au/'FORECAST_ANNUAL_REFIT_LOG.csv')
    require(len(fit)==72 and fit.groupby('refit_year').size().eq(9).all(),
            'Expected nine annual estimators across eight years')
    require(all(str(r.max_training_target_month)==f'{int(r.refit_year)-1}-12' for r in fit.itertuples()),
            'Future training target used')
    corr=np.load(base/'FORECAST_COMMON_LW_CORRELATIONS.npy',allow_pickle=False,mmap_mode='r')
    cov=np.load(base/'FORECAST_COVARIANCE_MATRICES_2018_2025.npy',allow_pickle=False,mmap_mode='r')
    comps=np.load(base/'FORECAST_FROZEN_ORIGINAL_COMPARATORS.npy',allow_pickle=False,mmap_mode='r')
    require(corr.shape==(96,25,25) and cov.shape==(1152,25,25) and comps.shape==(192,25,25),
            'Covariance array shapes invalid')
    covmeta=pd.read_csv(base/'FORECAST_COVARIANCE_MATRICES_METADATA.csv')
    require(len(covmeta)==1152 and not covmeta.duplicated(['model','target_month']).any(),
            'Covariance metadata invalid')
    month_map={m:i for i,m in enumerate(sorted(pred.target_month.unique()))}
    keyed={(k,m):grp.sort_values('portfolio_order').prediction_variance.to_numpy(float)
            for (k,m),grp in pred.groupby(['model','target_month'])}
    max_diag_error=0.;max_bridge_error=0.;min_eigenvalue=float('inf')
    for i,row in enumerate(covmeta.itertuples()):
        arr=np.asarray(cov[i]); r=np.asarray(corr[month_map[row.target_month]])
        v=keyed[(row.model,row.target_month)]
        reconstructed=np.sqrt(v)[:,None]*r*np.sqrt(v)[None,:]
        diag_error=float(np.max(np.abs(np.diag(arr)-v)))
        bridge_error=float(np.max(np.abs(arr-reconstructed)))
        require(np.allclose(arr,reconstructed,rtol=2e-13,atol=1e-16),
                'Covariance bridge mismatch')
        np.linalg.cholesky(arr)
        max_diag_error=max(max_diag_error,diag_error)
        max_bridge_error=max(max_bridge_error,bridge_error)
        min_eigenvalue=min(min_eigenvalue,float(np.linalg.eigvalsh(arr)[0]))
    for arr in corr:np.linalg.cholesky(arr)
    for arr in comps:np.linalg.cholesky(arr)
    floor_events=pred.loc[pred.was_nonpositive_raw.astype(bool),
                          ['model','target_month','portfolio_id','prediction_variance_raw']]
    clipped=pred.was_clipped.astype(bool)
    require(int(clipped.sum())==int(summary['n_clipped']), 'FORECAST summary floor count mismatch')
    require(int(pred.was_nonpositive_raw.astype(bool).sum())==int(summary['n_nonpositive_raw']),
            'FORECAST summary raw-nonpositive count mismatch')
    return {
        'status':'PASS_FORECAST_MAC_CONSTRUCTION_ONLY',
        'n_test_months':96, 'n_methods':12, 'n_forecast_rows':len(pred),
        'n_annual_fits':len(fit), 'covariances_spd_checked':len(cov),
        'n_clipped_mac':int(clipped.sum()), 'n_raw_nonpositive_mac':len(floor_events),
        'historical_frozen_floor_events':7,
        'raw_nonpositive_events':floor_events.to_dict('records'),
        'max_covariance_bridge_error':max_bridge_error,
        'max_covariance_diagonal_error':max_diag_error,
        'min_eigenvalue':min_eigenvalue,
        'all_covariance_cholesky':'PASS', 'no_test_scoring':True,
        'no_2026_data':True,
        'results_eligible_for_paper':False,
        'note':'FORECAST predictions constructed only; RISK outcome scoring and paper result comparison still required.'
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=pathlib.Path)
    parser.add_argument('--source',required=True,type=pathlib.Path)
    parser.add_argument('--feature-audit',required=True,type=pathlib.Path)
    parser.add_argument('--linear_models-gate',required=True,type=pathlib.Path)
    parser.add_argument('--tree_models-report',required=True,type=pathlib.Path)
    parser.add_argument('--private-linear_models4',required=True,type=pathlib.Path)
    parser.add_argument('--workdir',required=True,type=pathlib.Path,
                        help='NEW private directory outside GitHub checkout; large outputs stored here')
    parser.add_argument('--report',required=True,type=pathlib.Path)
    parser.add_argument('--log',required=True,type=pathlib.Path)
    args=parser.parse_args()
    root=args.root.expanduser().resolve()
    source=args.source.expanduser().resolve()
    work=args.workdir.expanduser().resolve()
    report=args.report.expanduser().resolve(); logfile=args.log.expanduser().resolve()
    data={'status':'FAIL_FORECAST_MAC','purpose':'FORECAST native Mac continuation, 2018–2025, no Docker, no GitHub changes',
          'original_configs_modified':False,'model_methods_changed':False,'paper_results_rewritten':False,
          'started_utc':datetime.now(timezone.utc).isoformat()}
    try:
        require(root!=work and root not in work.parents and work not in root.parents,
                'Private FORECAST working directory must be OUTSIDE project checkout')
        require(root not in report.parents and root not in logfile.parents,
                'Report and log must be OUTSIDE project checkout')
        # A failed attempt may already have created this directory. Never
        # delete or reuse it: choose a fresh sibling and keep its evidence.
        requested_work=work
        if work.exists():
            for attempt in range(2,1000):
                proposal=requested_work.with_name(f'{requested_work.name}_attempt_{attempt:02d}')
                if not proposal.exists():
                    work=proposal
                    break
            else:
                raise RuntimeError('Too many existing private forecast attempts')
        data['effective_private_workdir']=str(work)
        oldlock,context=verify_inputs(root,source,args.feature_audit.expanduser().resolve(),
                            args.linear_models_gate.expanduser().resolve(),args.tree_models_report.expanduser().resolve(),
                            args.private_linear_models4.expanduser().resolve())
        work.mkdir(parents=True,exist_ok=False)
        selected_dir=work/'selected_inputs';selected_dir.mkdir()
        linear_modelssel,tree_modelssel=extract_selected(args.private_linear_models4.expanduser().resolve(),selected_dir,oldlock)
        # Upstream validation has already checked the current research source
        # hashes and selected model parameters. Bind exactly the five renamed
        # input file identities; do not edit the source protocol or bypass the
        # strict SHA checks in src.nonlinear.forecasting.construct.load_lock.
        temporary,changed = make_ephemeral_forecast_lock(
            oldlock, root,
            root/'outputs/nonlinear/tables/FEATURE_ML_PANEL.csv',
            linear_modelssel, tree_modelssel)
        require(temporary['FEATURE_panel_sha256']==context['feature_sha'],
                'Audited Mac FEATURE identity differs from temporary FORECAST lock')
        # Keep all scientific model/feature/tuning/period/floor fields as originally frozen.
        temp_lock=work/'FORECAST_MAC_INPUT_IDENTITY_ONLY.json'
        temp_lock.write_text(json.dumps(temporary,indent=2,sort_keys=True)+'\n')
        # Hash matching rules in the original research implementation read this TEMP lock.
        env_out=work/'outputs'/'nonlinear'
        cmd=[sys.executable,'-m','src.nonlinear.forecasting.construct',
             '--zip',str(source),
             '--panel',str(root/'outputs/nonlinear/tables/FEATURE_ML_PANEL.csv'),
             '--linear_models-config',str(root/'configs/nonlinear/LINEAR_MODEL_CONFIGS.json'),
             '--tree_models-config',str(root/'configs/nonlinear/TREE_MODEL_PROTOCOL.json'),
             '--linear_models-selected',str(linear_modelssel),'--tree_models-selected',str(tree_modelssel),
             '--protocol',str(temp_lock),'--out',str(env_out)]
        report.parent.mkdir(parents=True,exist_ok=True);logfile.parent.mkdir(parents=True,exist_ok=True)
        logfile.write_text('MAC FORECAST native full original numerical calculations; temporary SHA identity substitution only\n'
                           'Historic frozen report stays untouched; no Mac historical-equivalence claim.\n',encoding='utf-8')
        print('FORECAST original 2018–2025 forecasts starting on Mac. No Docker / no GitHub upload.',flush=True)
        run_original(root,cmd,logfile)
        summary=read_json(env_out/'audit/FORECAST_CONSTRUCTION_SUMMARY.json')
        require(summary.get('status')=='BUILT_AND_MATH_QA_PASS','Original FORECAST source did not report QA PASS')
        qa=audit_forecasting(env_out,summary)
        data.update(status='PASS_FORECAST_MAC_CONSTRUCTION_ONLY',
                    input_identity_overrides=changed,original_lock_sha256=digest(root/'configs/nonlinear/FORECAST_PROTOCOL_LOCK.json'),
                    mac_temp_lock_sha256=digest(temp_lock),TREE={'state':'ACCEPTED_WITH_DISCLOSED_MAC_XGB_DIFFERENCES',**context},
                    forecasting_summary=summary,forecasting_independent_qa=qa,
                    private_outputs_directory=str(env_out),
                    results_caveat='Mac-local FORECAST outputs; may differ from historical Linux results; do not publish until RISK and paper audit.')
    except Exception as exc:
        data.update(error=f'{type(exc).__name__}: {exc}',traceback_tail=traceback.format_exc()[-2500:])
    data['completed_utc']=datetime.now(timezone.utc).isoformat()
    report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({'status':data['status'],'report':str(report),
                      'log':str(logfile),'private_workdir':str(work),
                      'error':data.get('error')},indent=2,ensure_ascii=False),flush=True)
    return 0 if data['status']=='PASS_FORECAST_MAC_CONSTRUCTION_ONLY' else 1

if __name__=='__main__':raise SystemExit(main())
