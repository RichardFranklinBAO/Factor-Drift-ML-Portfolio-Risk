#!/usr/bin/env python3
"""Private Mac EXPLAIN replay and machine-audited exploratory explainability.

Source model/TreeSHAP code stays byte-identical. This runner merely authorizes
locally authenticated Mac input SHA256 and replaces the historically fixed
2-event-month *reporting* with all 3 Mac-observed event months. No tuning,
GitHub changes, Docker, result overwrites, or 2026 evaluation.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib, io, json, os, pathlib, shutil, subprocess, sys, traceback, zipfile

SOURCE_SHA = '820936bd308756c3f66afbb211c9a2a929fed5f8fcf6253fc8a1dfbe2f7c7276'
MAC_PANEL_SHA = '375d06b62ef151189ff32d3a81aa1cc414d1e607ebe134506f4a22ca14338fb3'
GROUPS = [('Ridge_FullA','2020-06',3),('XGB-A','2022-10',1),('XGB-A','2023-04',3)]
MODEL_LIST = ['RF-A','RF-B','HistGB-A','HistGB-B','XGB-A','XGB-B','Ridge_FullA']
FORECAST_NAMES = ['FORECAST_COMMON_LW_CORRELATIONS.npy','FORECAST_COMMON_LW_CORRELATIONS_METADATA.csv',
'FORECAST_COMMON_LW_NUMERICAL_QA.csv','FORECAST_COVARIANCE_MATRICES_2018_2025.npy',
'FORECAST_COVARIANCE_MATRICES_METADATA.csv','FORECAST_FROZEN_ORIGINAL_COMPARATORS.npy',
'FORECAST_FROZEN_ORIGINAL_COMPARATORS_METADATA.csv','FORECAST_MARGINAL_FORECASTS_2018_2025.csv']
RISK_NAMES = ['RISK_25D_GAUSSIAN_MONTHLY.csv','RISK_GMVP_REBALANCE_WEIGHTS.csv',
            'RISK_GMVP_DAILY.csv','RISK_25D_MODEL_COMPARISON.csv',
            'RISK_GMVP_COST_SENSITIVITY.csv','RISK_MARGINAL_MODEL_COMPARISON.csv']

def req(cond, msg):
    if not cond: raise ValueError(msg)

def digest(path):
    h=hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        while chunk:=f.read(1<<20): h.update(chunk)
    return h.hexdigest()

def read_json(path):return json.loads(pathlib.Path(path).read_text(encoding='utf-8'))
def write_json(path,obj):
    path=pathlib.Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,default=str)+'\n',encoding='utf-8')

def copy(src,dst):
    src=pathlib.Path(src);dst=pathlib.Path(dst)
    req(src.is_file(),'Required existing private evidence missing: '+str(src))
    dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)

def fresh(path):
    if not path.exists():return path
    for i in range(2,100):
        p=path.with_name(path.name+f'_attempt_{i:02d}')
        if not p.exists():return p
    raise ValueError('No safe unused private EXPLAIN workdir')

def read_risk_evaluation_evidence(zippath):
    with zipfile.ZipFile(zippath) as z:
        req(z.testzip() is None,'RISK evidence ZIP is corrupt')
        o=json.loads(z.read('BC_RISK_Mac_Report.json'))
        req(o.get('status')=='PASS_RISK_MAC_SCORING_AND_QA_ONLY','RISK scoring audit not passed')
        req(o.get('risk_evaluation_gaussian_independent_audit',{}).get('status')=='PASS','RISK Gaussian independent audit failed')
        req(o.get('risk_evaluation_gmvp_independent_audit',{}).get('status')=='PASS','RISK GMVP independent audit failed')
        req(o.get('risk_evaluation_summary',{}).get('methods_full')==14,'RISK incomplete 14 model universe')
        req(o.get('risk_evaluation_summary',{}).get('n_days')==2011,'RISK evaluation calendar changed')
        req(o.get('risk_evaluation_summary',{}).get('source_sha256')==SOURCE_SHA,'RISK source vintage changed')
        groups=sorted((d['model'],d['month'],d['n_floored']) for d in o['flagged_month_audit']['observed_groups'])
        req(groups==sorted(GROUPS),'Mac anomalous month identities inconsistent')
        req(o['flagged_month_audit']['n_clipped']==7,'Mac RISK floor total changed')
        for name in ['RISK_25D_MODEL_COMPARISON.csv','RISK_GMVP_COST_SENSITIVITY.csv','RISK_MARGINAL_MODEL_COMPARISON.csv']:
            req('RISK_Summaries/'+name in z.namelist(),'RISK summary evidence missing: '+name)
        return o,{name:z.read('RISK_Summaries/'+name) for name in
                  ['RISK_25D_MODEL_COMPARISON.csv','RISK_GMVP_COST_SENSITIVITY.csv','RISK_MARGINAL_MODEL_COMPARISON.csv']}

def validate_input(root,source,forecastingreport,risk_evaluationzip):
    """Check frozen code and all Mac FORECAST/RISK inputs BEFORE model explanation.

    This is an identity/safety gate; the fitted model algorithms are imported
    unchanged from ``src/`` during the next phase.
    """
    import pandas as pd
    req(root.is_dir() and (root/'src/nonlinear/explainability/explain.py').is_file(),'Wrong project root')
    req(source.is_file() and digest(source)==SOURCE_SHA,'Unexpected FF25 ZIP vintage')
    inventory=read_json(root/'public_release/research_code_hashes.json')
    req(len(inventory)==69 and all((root/rel).is_file() and digest(root/rel)==sha for rel,sha in inventory.items()),
        '69 tracked code/config hashes not intact')
    # Load the FORECAST audit BEFORE referencing its approved Mac panel SHA256.
    # The previous runner read `forecasting` before assignment and aborted Step 07.
    forecasting=read_json(forecastingreport)
    p=root/'outputs/nonlinear/tables/FEATURE_ML_PANEL.csv'
    req(p.is_file() and digest(p)==forecasting['forecasting_summary']['panel_sha256'],'Unaudited Mac FEATURE source panel')
    req(forecasting.get('status')=='PASS_FORECAST_MAC_CONSTRUCTION_ONLY','FORECAST did not pass')
    req(forecasting['forecasting_independent_qa']['status']=='PASS_FORECAST_MAC_CONSTRUCTION_ONLY','FORECAST mathematical QA failed')
    req(forecasting['forecasting_summary']['source_zip_sha256']==SOURCE_SHA,'FORECAST source archive changed')
    req(forecasting['forecasting_summary']['n_hybrid_covariances']==1152,'FORECAST covariance count changed')
    req(forecasting['forecasting_summary']['n_marginal_rows']==28800,'FORECAST forecast row count changed')
    req(forecasting['forecasting_independent_qa']['n_clipped_mac']==7,'FORECAST floor count changed')
    req(forecasting.get('model_methods_changed') is False and forecasting.get('original_configs_modified') is False,
        'FORECAST scientific methods/configs altered')
    risk_evaluation,risk_evaluation_summary_bytes=read_risk_evaluation_evidence(risk_evaluationzip)
    forecastingsrc=pathlib.Path(forecasting['private_outputs_directory']).resolve()
    risk_evaluationsrc=pathlib.Path(risk_evaluation['private_workdir']).resolve()/'outputs/nonlinear/risk_evaluation'
    req(forecastingsrc.is_dir() and risk_evaluationsrc.is_dir(),'Original private FORECAST/RISK results not found on Mac')
    req(root not in forecastingsrc.parents and root not in risk_evaluationsrc.parents,'FORECAST/RISK should be private workdirs')
    for fname in FORECAST_NAMES:
        req(digest(forecastingsrc/'forecasts'/fname)==forecasting['forecasting_summary']['file_sha256'][fname],
            'FORECAST source changed: '+fname)
    for fname,content in risk_evaluation_summary_bytes.items():
        req((risk_evaluationsrc/fname).read_bytes()==content,'RISK private result differs from uploaded audited summary: '+fname)
    # Beyond summaries, original granular files must have expected structure.
    g=pd.read_csv(risk_evaluationsrc/'RISK_25D_GAUSSIAN_MONTHLY.csv')
    req(len(g)==14*96 and {'month','model','loss_sum','logdet_sum','quadratic_sum'} <= set(g),
        'RISK Gaussian monthly records incomplete')
    w=pd.read_csv(risk_evaluationsrc/'RISK_GMVP_REBALANCE_WEIGHTS.csv')
    req(len(w)==14*96*25,'RISK original GMVP monthly weights incomplete')
    d=pd.read_csv(risk_evaluationsrc/'RISK_GMVP_DAILY.csv')
    req(len(d)==14*2011,'RISK original GMVP daily result incomplete')
    return forecasting,risk_evaluation,forecastingsrc,risk_evaluationsrc

# Deliberately switch *only* the pre-EXPLAIN bytewise Linux lock to an explicit,
# tightly scoped Mac hash gate. All model fitting and TreeSHAP functions remain
# exactly the code in src.nonlinear.explainability.explain.
CHUNK_CODE = r'''
import json,hashlib,sys
from pathlib import Path
from src.nonlinear.explainability import explain as m
work=Path(sys.argv[1]);ff=Path(sys.argv[2]);out=Path(sys.argv[3]);yrs=[int(x) for x in sys.argv[4:]]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
expect=json.loads((work/'mac_explainability_input_gate.json').read_text())
def mac_check(root,lock,raw_zip,release_curation=False,public_rebuild=False):
    assert Path(root).resolve()==work.resolve()
    assert sha(raw_zip)==expect['source']
    for rel,h in expect['sha256'].items():
        if sha(work/rel)!=h:raise ValueError('EXPLAIN Mac input changed: '+rel)
    return {'status':'PASS_MAC_INPUT_SHA256','checked':len(expect['sha256'])}
m.check_freeze=mac_check
result=m.build(work,ff,out,years=yrs)
assert result['status']=='PARTIAL_RECONSTRUCTED'
print(json.dumps(result,indent=2))
'''

def run_chunk(work,source,out,years,log,root):
    cmd=[sys.executable,'-c',CHUNK_CODE,str(work),str(source),str(out),*[str(y) for y in years]]
    env=dict(os.environ)
    env.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
               PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1',
               PYTHONPATH=str(root)+os.pathsep+env.get('PYTHONPATH',''))
    with log.open('a',encoding='utf-8') as f:
        f.write('\n=== Original EXPLAIN model / SHAP code, years '+str(years)+' ===\n');f.flush()
        r=subprocess.run(cmd,cwd=work,env=env,stdout=f,stderr=subprocess.STDOUT,text=True)
        f.write('\nRETURN_CODE='+str(r.returncode)+'\n')
    req(r.returncode==0,'EXPLAIN model/SHAP replay failed for '+str(years)+'; see '+str(log))


def finish_mac(work,source,out,report_obj):
    """Join original EXPLAIN replay parts and audit Mac-specific failure cases.

    No new fit or SHAP calculation happens in this function. This is purely
    explanation aggregation and Gaussian/GMVP reconciliation.
    """
    import numpy as np,pandas as pd
    from scipy.linalg import solve_triangular
    from src.nonlinear.risk_evaluation.evaluate import source_returns
    frames={}
    for tag in ['recon','shap','background','cutoffs','ridge','xgb_case_features','histgb_sensitivity','methods']:
        dfs=[]
        for a,b in [(2018,2020),(2021,2023),(2024,2025)]:
            f=out/'parts'/f'EXPLAIN_{tag}_{a}_{b}.csv'
            req(f.is_file(), 'EXPLAIN incomplete replay part: '+str(f))
            if f.stat().st_size>10:dfs.append(pd.read_csv(f))
        req(bool(dfs),'No EXPLAIN part '+tag)
        frames[tag]=pd.concat(dfs,ignore_index=True)
    r=frames['recon'];shap=frames['shap'];cuts=frames['cutoffs'];sen=frames['histgb_sensitivity'];m=frames['methods']
    req(len(r)==56 and int(r.n_rows.sum())==16800,'EXPLAIN did not replay all 56 fits / 16800 predictions')
    req(set(zip(r.model,r.year))=={(x,y) for x in MODEL_LIST for y in range(2018,2026)},
        'EXPLAIN missing model/year replay')
    req(int(r.n_clipped.sum())==7,'EXPLAIN prediction floors differ from Mac FORECAST/RISK')
    req(float(r.max_abs_raw_error.max())<=5e-12,'EXPLAIN raw predictions differ from FORECAST')
    req(len(cuts)==8 and set(cuts.refit_year)==set(range(2018,2026)), 'EXPLAIN training-year cutoffs incorrect')
    req(all(cuts.train_last_target==cuts.refit_year.sub(1).astype(str)+'-12'),
        'EXPLAIN refit leaked future labels')
    req(set(m.model)==set(MODEL_LIST)-{'Ridge_FullA'},'EXPLAIN explanation method coverage differs')
    req(set(sen.model)=={'HistGB-A','HistGB-B'},'HistGB sensitivity must NOT be mislabeled SHAP')
    req(set(shap.model)=={'RF-A','RF-B','XGB-A','XGB-B'},'EXPLAIN TreeSHAP model coverage incomplete')
    req(np.isfinite(shap.shap_value.to_numpy(float)).all(), 'EXPLAIN SHAP has nonfinite contributions')
    req(int(shap.loc[shap.model.eq('XGB-A')].groupby(['target_month','portfolio_id']).was_clipped.first().sum())==4,
        'EXPLAIN Mac XGB-A four flagged assets not preserved')
    # Map actual RISK month accounting, not the obsolete two-month Linux story.
    predictions=pd.read_csv(work/'outputs/nonlinear/forecasts/FORECAST_MARGINAL_FORECASTS_2018_2025.csv')
    cases=predictions.loc[predictions.was_clipped.astype(bool)].copy()
    req(len(cases)==7,'Mac EXPLAIN floor-event list incomplete')
    req(sorted((a,b,len(g)) for (a,b),g in cases.groupby(['model','target_month']))==sorted(GROUPS),
        'Observed Mac floor groups not respected')
    targets=pd.read_csv(work/'outputs/nonlinear/tables/FEATURE_ML_PANEL.csv',usecols=['target_month','portfolio_order','target_variance'])
    cases=cases.merge(targets,on=['target_month','portfolio_order'],how='left',validate='one_to_one')
    req(cases.target_variance.notna().all(),'EXPLAIN case target linkage missing')
    cases['target_over_floor']=cases.target_variance/cases.prediction_variance
    cases.to_csv(out/'EXPLAIN_MAC_FLAGGED_PORTFOLIOS.csv',index=False,float_format='%.17g')
    mac_shap=shap.loc[shap.model.eq('XGB-A')].merge(cases[['model','target_month','portfolio_order']],
        on=['model','target_month','portfolio_order'],how='inner',validate='many_to_one')
    req(set(mac_shap.target_month)=={b for a,b,c in GROUPS if a=='XGB-A'},
        'XGB Mac explanation is missing an observed floor month')
    mac_shap.to_csv(out/'EXPLAIN_MAC_XGBA_FLAGGED_RAW_SHAP.csv',index=False,float_format='%.17g')
    # Monthly group, not asset-observation bootstrap units.
    monthly=(shap.assign(abs_shap=lambda d:d.shap_value.abs())
             .groupby(['model','target_month','feature'],sort=True)
             .agg(mean_abs_shap=('abs_shap','mean'),mean_signed_shap=('shap_value','mean'),
                  n_portfolios=('portfolio_id','nunique')).reset_index())
    monthly['monthly_total_mean_abs']=monthly.groupby(['model','target_month']).mean_abs_shap.transform('sum')
    monthly['feature_share_abs']=monthly.mean_abs_shap/monthly.monthly_total_mean_abs
    yearly=(monthly.assign(year=lambda d:d.target_month.str[:4])
            .groupby(['model','year','feature'],sort=True)
            .agg(avg_month_mean_abs_shap=('mean_abs_shap','mean'),avg_month_share=('feature_share_abs','mean'),
                 n_months=('target_month','nunique')).reset_index())
    for model in ['RF-A','RF-B','XGB-A','XGB-B']:
        req(monthly.loc[monthly.model==model].target_month.nunique()==(96 if model.startswith('XGB') else 33),
            'EXPLAIN time sample does not match original SHAP protocol: '+model)
    gm=(shap.groupby('model').agg(n_contribution_records=('feature','size'),
            max_abs_additivity_error=('additivity_error',lambda x:float(np.max(np.abs(x)))),
            n_original_tolerance_failures=('passes_original_1e_10_check',lambda x:int((~x.astype(bool)).sum())))
        .reset_index())
    monthly.to_csv(out/'EXPLAIN_MAC_SHAP_MONTHLY_GLOBAL.csv',index=False,float_format='%.17g')
    yearly.to_csv(out/'EXPLAIN_MAC_SHAP_YEARLY_GLOBAL.csv',index=False,float_format='%.17g')
    gm.to_csv(out/'EXPLAIN_MAC_SHAP_ADDITIVITY.csv',index=False,float_format='%.17g')
    # Realize the original EXPLAIN two-case 25D spectral accounting for each of the
    # THREE actual Mac event months. No change to original Gaussian math.
    returns=source_returns(source)
    fore=work/'outputs/nonlinear/forecasts'
    cov=np.load(fore/'FORECAST_COVARIANCE_MATRICES_2018_2025.npy')
    covmeta=pd.read_csv(fore/'FORECAST_COVARIANCE_MATRICES_METADATA.csv')
    original=np.load(fore/'FORECAST_FROZEN_ORIGINAL_COMPARATORS.npy')
    ometa=pd.read_csv(fore/'FORECAST_FROZEN_ORIGINAL_COMPARATORS_METADATA.csv')
    gauss=pd.read_csv(work/'outputs/nonlinear/risk_evaluation/RISK_25D_GAUSSIAN_MONTHLY.csv')
    weights=pd.read_csv(work/'outputs/nonlinear/risk_evaluation/RISK_GMVP_REBALANCE_WEIGHTS.csv')
    daily=pd.read_csv(work/'outputs/nonlinear/risk_evaluation/RISK_GMVP_DAILY.csv')
    rows=[];spec=[];port=[]
    for fam,month,count in GROUPS:
        comparators=[fam,'HAR_Ridge' if fam=='Ridge_FullA' else 'XGB-B','LedoitWolf-250','LH1500-EWMA40']
        for model in comparators:
            if model in ['LedoitWolf-250','LH1500-EWMA40']:
                ix=ometa.index[(ometa.model==model)&(ometa.target_month==month)].tolist()
                req(len(ix)==1,'Missing original comparator matrix');matrix=original[ix[0]]
            else:
                ix=covmeta.index[(covmeta.model==model)&(covmeta.target_month==month)].tolist()
                req(len(ix)==1,'Missing Mac covariance matrix');matrix=cov[ix[0]]
            obs=returns.loc[returns.index.to_period('M')==pd.Period(month)].to_numpy(float)
            L=np.linalg.cholesky(matrix)
            logdet=float(2*len(obs)*np.log(np.diag(L)).sum())
            w=solve_triangular(L,obs.T,lower=True,check_finite=True)
            quad=float(np.square(w).sum())
            eig,vec=np.linalg.eigh(matrix)
            energy=np.square(obs@vec).sum(axis=0)/eig
            req(np.isclose(quad,energy.sum(),rtol=1e-8,atol=1e-5),'EXPLAIN spectral decomposition inconsistent')
            old=gauss.loc[(gauss.month==month)&(gauss.model==model)]
            req(len(old)==1,'EXPLAIN corresponding RISK monthly result missing')
            old=old.iloc[0]
            delta=max(abs(old.logdet_sum-logdet),abs(old.quadratic_sum-quad),abs(old.loss_sum-(logdet+quad)))
            req(delta<=max(1e-4,1e-9*abs(old.loss_sum)),f'EXPLAIN Gaussian discrepancy: {model} {month} {delta}')
            rows.append(dict(model=model,month=month,flagged_model=fam,flagged_assets=count,
                n_days=len(obs),logdet_sum=logdet,quadratic_sum=quad,
                gaussian_loss_sum=logdet+quad,risk_evaluation_reconciliation_error=delta,
                min_eigenvalue=float(eig.min()),condition_number=float(eig.max()/eig.min()),
                largest_precision_mode_share=float(energy.max()/quad)))
            for i in np.argsort(energy)[::-1]:
                spec.append(dict(model=model,month=month,eigenmode_ascending_index=int(i),
                    eigenvalue=float(eig[i]),precision_quadratic_contribution=float(energy[i]),
                    share_of_quadratic=float(energy[i]/quad)))
            affected=set(cases.loc[(cases.model==fam)&(cases.target_month==month)].portfolio_order.astype(int))
            ww=weights[(weights.period==month)&(weights.method==model)]
            dd=daily[(daily.period==month)&(daily.method==model)]
            req(len(ww)==25 and len(dd)==len(obs),'EXPLAIN GMVP month sample missing')
            v=ww.set_index('portfolio_order').target_weight
            gr=dd.gross_return.to_numpy(float)
            port.append(dict(model=model,month=month,flagged_model=fam,
                n_floored_portfolios=count,weight_on_floored_portfolios=float(v.loc[list(affected)].sum()),
                max_weight=float(v.max()),n_at_cap=int(np.sum(v>=0.15-1e-7)),
                month_return_gross=float(np.prod(1+gr)-1),
                month_realized_ann_vol=float(np.std(gr,ddof=1)*np.sqrt(252))))
    pd.DataFrame(rows).to_csv(out/'EXPLAIN_MAC_THREE_CASE_GAUSSIAN.csv',index=False,float_format='%.17g')
    pd.DataFrame(spec).to_csv(out/'EXPLAIN_MAC_THREE_CASE_EIGENMODES.csv',index=False,float_format='%.17g')
    pd.DataFrame(port).to_csv(out/'EXPLAIN_MAC_THREE_CASE_GMVP.csv',index=False,float_format='%.17g')
    for tag,name in [('recon','EXPLAIN_MAC_ANNUAL_REBUILD.csv'),('background','EXPLAIN_MAC_BACKGROUND_PROVENANCE.csv'),
        ('cutoffs','EXPLAIN_MAC_TRAINING_CUTOFF.csv'),('ridge','EXPLAIN_MAC_RIDGE_LINEAR_CASE.csv'),
        ('histgb_sensitivity','EXPLAIN_MAC_HISTGB_SENSITIVITY_NOT_SHAP.csv'),
        ('methods','EXPLAIN_MAC_METHOD_AUDIT.csv')]:
        frames[tag].to_csv(out/name,index=False,float_format='%.17g')
    outcome={
        'status':'PASS_EXPLAIN_MAC_EXPLAINABILITY_ONLY',
        'model_year_fits':len(r),'raw_predictions_reconciled':int(r.n_rows.sum()),
        'max_raw_prediction_difference':float(r.max_abs_raw_error.max()),
        'clipped_predictions_reconciled':int(r.n_clipped.sum()),
        'mac_floor_groups':[{'model':a,'month':b,'n_floored':c} for a,b,c in GROUPS],
        'EXPLAIN_2022_october_case_included':any(b=='2022-10' for a,b,c in GROUPS),
        'tree_shap_contribution_rows':len(shap),
        'tree_shap_model_families':sorted(set(shap.model)),
        'tree_shap_additivity_max_error':float(gm.max_abs_additivity_error.max()),
        'original_strict_shap_tolerance_violations':int(gm.n_original_tolerance_failures.sum()),
        'histgb_non_shap_sensitivity_rows':len(sen),
        'monthly_shap_rows':len(monthly),
        'gmvp_and_gaussian_cases_reconciled':len(rows),
        'case_months':sorted({b for a,b,c in GROUPS}),
        'mac_evidence_scope':'Native Apple Silicon 2018-2025 retrospective explanation; NOT Linux-exact EXPLAIN reproduction or publication signoff',
        'no_new_tuning':True,'no_2026_outcomes':True}
    report_obj.update(outcome)
    return outcome

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=pathlib.Path)
    p.add_argument('--source',required=True,type=pathlib.Path)
    p.add_argument('--forecasting-report',required=True,type=pathlib.Path)
    p.add_argument('--risk_evaluation-evidence',required=True,type=pathlib.Path)
    p.add_argument('--workdir',required=True,type=pathlib.Path)
    p.add_argument('--report',required=True,type=pathlib.Path)
    p.add_argument('--log',required=True,type=pathlib.Path)
    p.add_argument('--evidence-zip',required=True,type=pathlib.Path)
    args=p.parse_args()
    root=args.root.expanduser().resolve();source=args.source.expanduser().resolve()
    forecastingr=args.forecasting_report.expanduser().resolve();risk_evaluationz=args.risk_evaluation_evidence.expanduser().resolve()
    work=args.workdir.expanduser().resolve();report=args.report.expanduser().resolve()
    log=args.log.expanduser().resolve();ez=args.evidence_zip.expanduser().resolve()
    payload={'status':'FAIL_EXPLAIN_MAC','started_utc':datetime.now(timezone.utc).isoformat(),
             'no_github_changes':True,'no_original_model_source_changes':True}
    global GROUPS
    try:
        from collections import Counter
        raw=read_json(forecastingr)['forecasting_independent_qa']['raw_nonpositive_events']
        groups=Counter((e['model'],e['target_month']) for e in raw)
        req(len(raw)==7 and sum(n for (m,month),n in groups.items() if m=='XGB-A')==4,
            'Changed Mac floor count/family; independent research review required')
        GROUPS=sorted((m,month,n) for (m,month),n in groups.items())
        req(all(root not in path.parents and root!=path for path in [work,report,log,ez]),
            'EXPLAIN private output paths cannot live inside GitHub repository')
        req(forecastingr.is_file() and risk_evaluationz.is_file(),'Missing approved FORECAST report or RISK evidence')
        forecasting,risk_evaluation,forecastingsrc,risk_evaluationsrc=validate_input(root,source,forecastingr,risk_evaluationz)
        work=fresh(work)
        req(not work.exists(),'Work directory unsafe');work.mkdir(parents=True)
        out=work/'outputs/nonlinear/explainability';out.mkdir(parents=True)
        payload['private_workdir']=str(work)
        # Only scientific inputs, never old precomputed EXPLAIN releases.
        cfg=['configs/nonlinear/EXPLAIN_PROTOCOL_LOCK.json',
             'configs/nonlinear/FORECAST_PROTOCOL_LOCK.json',
             'configs/nonlinear/TREE_MODEL_PROTOCOL.json']
        for rel in cfg:copy(root/rel,work/rel)
        copy(root/'outputs/nonlinear/tables/FEATURE_ML_PANEL.csv',work/'outputs/nonlinear/tables/FEATURE_ML_PANEL.csv')
        for fname in FORECAST_NAMES:
            copy(forecastingsrc/'forecasts'/fname,work/'outputs/nonlinear/forecasts'/fname)
        for fname in RISK_NAMES:
            copy(risk_evaluationsrc/fname,work/'outputs/nonlinear/risk_evaluation'/fname)
        guarded=[*cfg,'outputs/nonlinear/tables/FEATURE_ML_PANEL.csv',
                 *(f'outputs/nonlinear/forecasts/{name}' for name in FORECAST_NAMES),
                 *(f'outputs/nonlinear/risk_evaluation/{name}' for name in RISK_NAMES)]
        write_json(work/'mac_explainability_input_gate.json',{'source':SOURCE_SHA,
             'sha256':{rel:digest(work/rel) for rel in guarded},
             'scope':'Mac-specific SHA input identity, no original Linux bytewise claim'})
        log.parent.mkdir(parents=True,exist_ok=True)
        log.write_text('EXPLAIN Mac private replay; original EXPLAIN fitted models + TreeSHAP source unchanged.\n'
            'The Linux-frozen bytewise gate is replaced only in memory with checked Mac artifact identities.\n'
            'Observed Mac floor months are included in adapted reporting.\n',encoding='utf-8')
        for years in ([2018,2019,2020],[2021,2022,2023],[2024,2025]):
            print('EXPLAIN replay: '+','.join(map(str,years)),flush=True)
            run_chunk(work,source,out,years,log,root)
        sys.path.insert(0,str(root))  # Mac entrypoint: make frozen src/ imports resolvable
        outcome=finish_mac(work,source,out,payload)
        payload['completed_utc']=datetime.now(timezone.utc).isoformat()
        write_json(report,payload)
        ez.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(ez,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            z.write(report,arcname='BC_EXPLAIN_Mac_Report.json')
            z.write(log,arcname='BC_EXPLAIN_Mac.log')
            for name in ['EXPLAIN_MAC_ANNUAL_REBUILD.csv','EXPLAIN_MAC_SHAP_ADDITIVITY.csv',
                'EXPLAIN_MAC_FLAGGED_PORTFOLIOS.csv','EXPLAIN_MAC_XGBA_FLAGGED_RAW_SHAP.csv',
                'EXPLAIN_MAC_SHAP_YEARLY_GLOBAL.csv','EXPLAIN_MAC_SHAP_MONTHLY_GLOBAL.csv',
                'EXPLAIN_MAC_THREE_CASE_GAUSSIAN.csv','EXPLAIN_MAC_THREE_CASE_EIGENMODES.csv',
                'EXPLAIN_MAC_THREE_CASE_GMVP.csv','EXPLAIN_MAC_METHOD_AUDIT.csv','EXPLAIN_MAC_HISTGB_SENSITIVITY_NOT_SHAP.csv']:
                z.write(out/name,arcname='EXPLAIN_Summaries/'+name)
        payload['evidence_zip_sha256']=digest(ez)
        write_json(report,payload)
        print('EXPLAIN MAC EXPLANATION PASS; evidence:',ez,flush=True)
    except Exception as e:
        payload.update(status='FAIL_EXPLAIN_MAC',error=f'{type(e).__name__}: {e}',
                       traceback=traceback.format_exc(limit=8))
        write_json(report,payload)
        print('EXPLAIN MAC REVISE:',e,'\nCheck log:',log,flush=True)
        raise SystemExit(1)
if __name__=='__main__':main()
