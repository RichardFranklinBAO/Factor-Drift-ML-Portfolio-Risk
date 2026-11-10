"""One command -> 8 Mac-native research stages with independent private outputs.

Frozen model implementations are NEVER modified.  History-dependent Mac-native
XGBoost deviations are preserved in audit and propagate to the actual paper tables.
"""
from __future__ import annotations
import argparse,hashlib,json,os,shutil,subprocess,sys,traceback
from datetime import datetime,timezone
from pathlib import Path
from .common import write,read,need,digest
from .bootstrap import materialize_private_workspace

PROJECT=Path(__file__).resolve().parents[2]
STEPS=[
 ('01','Data Loading & Quality Assessment','scripts.step_01_data_validation.run'),
 ('02','Factor Structure & Baseline Risk Models','scripts.step_02_factor_drift.run'),
 ('03','Feature Engineering & Leakage Audit','scripts.step_03_feature_engineering.run'),
 ('04','Machine Learning & Hyperparameter Tuning','scripts.step_04_ml_tuning.run'),
 ('05','Out-of-Sample Risk Forecasting','scripts.step_05_forecasting.run'),
 ('06','Gaussian Risk & Portfolio Evaluation','scripts.step_06_risk_and_gmvp.run'),
 ('07','Model Explainability & Anomaly Analysis','scripts.step_07_explainability.run'),
 ('08','Results, Figures & Reproducibility Export','scripts.step_08_figures_and_export.run'),
]

def clone_private(root,work):
    need(not work.exists(),'Private workspace already exists. To continue, run --resume')
    def ignore(dirname,names):
        excluded={'.DS_Store','__MACOSX','.git','.venv','__pycache__','.pytest_cache','.mypy_cache'}
        return [name for name in names if name in excluded or name.endswith('.pyc')]
    shutil.copytree(root,work,ignore=ignore)
    (work/'.gitignore').write_text('# Private generated workspace: do not publish.\n',encoding='utf8')
    # Build compatibility paths only INSIDE the private run (not in the clean source checkout).
    materialize_private_workspace(work, root.parent)

def run_main(argv=None):
    ap=argparse.ArgumentParser(description='Mac-native eight-step empirical finance research runner (no Docker).')
    ap.add_argument('--source',type=Path,default=Path.home()/'Downloads/25_Portfolios_5x5_Daily_CSV.zip',
                    help='Exact source-vintage official FF25 ZIP; NEVER packaged with repository')
    ap.add_argument('--run-dir',type=Path,default=Path.home()/'Downloads/Factor_Drift_Research_Run',
                    help='Private reproducibility workspace OUTSIDE repository (default: ~/Downloads/Factor_Drift_Research_Run)')
    ap.add_argument('--plan',action='store_true',help='Print steps and exit, no data required')
    ap.add_argument('--resume',action='store_true',help='Skip steps previously completed in this run directory')
    ap.add_argument('--from-step',type=int,choices=range(1,9),default=1,help='Start at step number; requires earlier completed steps')
    ap.add_argument('--only-step',type=int,choices=range(1,9),help='Run only one step; requires prior steps completed')
    args=ap.parse_args(argv)
    if args.plan:
        print('Source:',args.source.expanduser());print('Private output:',args.run_dir.expanduser())
        for idx,label,_ in STEPS:print(f'Step {idx}: {label}')
        print('No Docker. Frozen model methods. No 2026 outcomes. Mac-native results require scientific review.')
        return 0
    root=PROJECT;run_dir=args.run_dir.expanduser().resolve();source=args.source.expanduser().resolve()
    need(root.is_dir() and (root/'scripts/step_05_forecasting/methods/nonlinear/forecasting/construct.py').is_file(),'Incorrect self-contained research code folder')
    need(source.is_file(),'Missing FF25 source ZIP: '+str(source))
    need(digest(source)=='820936bd308756c3f66afbb211c9a2a929fed5f8fcf6253fc8a1dfbe2f7c7276',
         'Original FF25 ZIP vintage mismatch; abort before computing data')
    repository_root = root.parent if (root.parent/'README.md').is_file() else root
    need(repository_root not in run_dir.parents and run_dir != repository_root
         and run_dir not in repository_root.parents,
         'Private run-dir must be OUTSIDE the whole research repository')
    work=run_dir/'workspace';reports=run_dir/'reports';logs=run_dir/'logs';state_file=run_dir/'pipeline_status.json'
    if not run_dir.exists():
        need(not args.resume and args.from_step==1 and args.only_step in (None,1),
             'This run directory does not exist; start with default Step 01')
        run_dir.mkdir(parents=True)
    if state_file.exists():
        need(args.resume or args.only_step is not None or args.from_step>1,
             'Run directory already initialized. Use --resume to skip completed stages, or choose a new --run-dir')
        state=read(state_file)
        need(state.get('source_sha256')==digest(source),'Cannot change source FF25 vintage inside existing run')
        need(state.get('code_root')==str(root),'Cannot resume with a different code package')
        need(work.is_dir(),'Private workspace missing; cannot resume')
    else:
        need(not any(run_dir.iterdir()),'Existing nonempty folder without pipeline metadata; choose a clean run directory')
        clone_private(root,work)
        state={'status':'IN_PROGRESS','code_root':str(root),'source_sha256':digest(source),
               'started_utc':datetime.now(timezone.utc).isoformat(),'steps':{}}
        write(state_file,state)
    reports.mkdir(exist_ok=True);logs.mkdir(exist_ok=True);(run_dir/'private').mkdir(exist_ok=True)
    ctx=run_dir/'pipeline_context.json'
    write(ctx,dict(source=str(source),run_dir=str(run_dir),workspace=str(work),reports=str(reports)))
    (run_dir/'PRIVATE_DERIVED_DO_NOT_PUSH.txt').write_text('Never publish this directory; contains FF25-derived research evidence.\n')
    first=args.only_step or args.from_step
    last=args.only_step or 8
    for idx,label,mod in STEPS:
        n=int(idx)
        if n<first:
            need(state['steps'].get(idx,{}).get('status')=='PASS',
                 f'Cannot jump to Step {first}; Step {idx} was not completed')
    for idx,label,mod in STEPS:
        n=int(idx)
        if n<first or n>last:continue
        record=state['steps'].get(idx,{})
        if record.get('status')=='PASS':
            if args.resume:
                print(f'=== SKIP Step {idx}: {label} (already PASS) ===',flush=True)
                continue
            raise RuntimeError(f'Step {idx} already passed. Use --resume or new run-dir')
        print(f'\n=== Step {idx} / 08: {label} ===',flush=True)
        logfile=logs/f'step_{idx}.log'
        env=dict(os.environ)
        env.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
                   PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1',
                   PYTHONPATH=str(work)+os.pathsep+env.get('PYTHONPATH',''))
        state['steps'][idx]={'label':label,'status':'RUNNING',
            'started_utc':datetime.now(timezone.utc).isoformat(),'log':str(logfile)}
        write(state_file,state)
        command=[sys.executable,'-m',mod,str(ctx)]
        with logfile.open('w',encoding='utf8') as log:
            log.write('COMMAND: '+' '.join(command)+'\n');log.flush()
            proc=subprocess.Popen(command,cwd=work,env=env,stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in proc.stdout:
                sys.stdout.write(line);log.write(line)
            code=proc.wait()
            log.write(f'\nEXIT_CODE={code}\n')
        state['steps'][idx]['exit_code']=code
        state['steps'][idx]['ended_utc']=datetime.now(timezone.utc).isoformat()
        if code:
            state['steps'][idx]['status']='FAIL'
            state['status']='BLOCKED_STEP_'+idx
            write(state_file,state)
            print(f'\nSTOPPED Step {idx}. Keep everything; inspect {logfile}',file=sys.stderr)
            print('Resume after a verified fix: python run_pipeline.py --resume --source ...',file=sys.stderr)
            return code
        state['steps'][idx]['status']='PASS'
        write(state_file,state)
    if state['steps'].get('08',{}).get('status')=='PASS':
        final=read(reports/'step08_paper_inputs.json')
        state['status']='COMPLETE_RESEARCH_PIPELINE'
        state['paper_input_bundle']=final['bundle']
        state['completed_utc']=datetime.now(timezone.utc).isoformat()
        write(state_file,state)
        print('\nALL EIGHT STEPS COMPLETE — Mac computations, results and figures exported.',flush=True)
        print('Research results and figures bundle for review:',final['bundle'],flush=True)
        print('Do NOT publish the private research run directory or source-derived NPY/CSV.',flush=True)
    else:
        print('Requested step(s) complete. Use --resume to continue.',flush=True)
    return 0

if __name__=='__main__':raise SystemExit(run_main())
