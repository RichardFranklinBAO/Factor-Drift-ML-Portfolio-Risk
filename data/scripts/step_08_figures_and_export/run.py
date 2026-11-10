"""STEP 08 — Export new Mac results, figures and reproducibility evidence.

Input:  Audited risk scores and explanation output from one local run.
Process: Build 14-model Gaussian/GMVP comparisons, bootstrap tables, event
         figures and TreeSHAP summaries, without cross-edition comparisons.
Output:  MAC_PAPER_RESULTS_AND_FIGURES_FOR_REVIEW.zip and paper_inputs/.
Safety:  No external data/private granular prediction files in final review ZIP;
         no automatic paper text claims or raw outcome redistribution.
"""
from __future__ import annotations
from pathlib import Path
import csv,hashlib,io,json,sys,zipfile
from scripts.pipeline.common import paths,read,write,digest,need

RISK_REQUIRED=['RISK_25D_MODEL_COMPARISON.csv','RISK_MARGINAL_MODEL_COMPARISON.csv',
 'RISK_FIXED_EW_MODEL_COMPARISON.csv','RISK_GMVP_COST_SENSITIVITY.csv',
 'RISK_EXPLORATORY_PAIRED_BOOTSTRAP.csv','RISK_MAC_FLAGGED_PORTFOLIOS.csv',
 'RISK_MAC_FLAGGED_MONTH_ATTRIBUTION.csv']
EXPLAIN_REQUIRED=['EXPLAIN_MAC_ANNUAL_REBUILD.csv','EXPLAIN_MAC_SHAP_ADDITIVITY.csv',
 'EXPLAIN_MAC_FLAGGED_PORTFOLIOS.csv','EXPLAIN_MAC_XGBA_FLAGGED_RAW_SHAP.csv',
 'EXPLAIN_MAC_SHAP_YEARLY_GLOBAL.csv','EXPLAIN_MAC_SHAP_MONTHLY_GLOBAL.csv',
 'EXPLAIN_MAC_THREE_CASE_GAUSSIAN.csv','EXPLAIN_MAC_THREE_CASE_EIGENMODES.csv',
 'EXPLAIN_MAC_THREE_CASE_GMVP.csv','EXPLAIN_MAC_METHOD_AUDIT.csv']

def archive_data(zip_path, names, prefix):
    output={}
    with zipfile.ZipFile(zip_path) as z:
        need(z.testzip() is None,'Corrupted evidence ZIP: '+str(zip_path))
        for name in names:
            key=prefix+name
            need(key in z.namelist(),f'Missing generated evidence: {key}')
            output[name]=z.read(key)
    return output

def plot_all(tables,figures):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np
    def df(name):return pd.read_csv(tables/name)
    paths=[]
    # 1. Main head-to-head: standard models separated from floor-driven outliers.
    gauss=df('RISK_25D_MODEL_COMPARISON.csv').sort_values('mean_daily_gaussian_loss')
    fig,ax=plt.subplots(figsize=(12,7))
    ax.barh(gauss.model,gauss.mean_daily_gaussian_loss)
    ax.set_xscale('symlog',linthresh=250)
    ax.invert_yaxis();ax.set_xlabel('Mean daily 25D Gaussian loss (symlog; lower is better)')
    ax.set_title('Gaussian risk score: 14 models, 2018–2025')
    fig.tight_layout();file=figures/'01_gaussian_loss_14_models.png';fig.savefig(file,dpi=175);plt.close(fig);paths.append(file)
    # 2. GMVP: 14 models, unique cost point (0 bps), do not mix turnover or net strategies.
    gm=df('RISK_GMVP_COST_SENSITIVITY.csv')
    # Prefer explicit 0 cost rows, source produces cost sweep.
    z=gm.loc[np.isclose(gm.total_cost_bps_per_side.astype(float),0.0)].copy()
    need(z.method.nunique()==14,'GMVP report lacks 14 methods at cost zero')
    z=z.drop_duplicates('method').sort_values('annualized_realized_vol_gross')
    fig,ax=plt.subplots(figsize=(12,7))
    ax.barh(z.method,z.annualized_realized_vol_gross*100)
    ax.invert_yaxis();ax.set_xlabel('Gross realized annual volatility (%)')
    ax.set_title('Past-only constrained GMVP: 2018–2025')
    fig.tight_layout();file=figures/'02_gmvp_gross_volatility.png';fig.savefig(file,dpi=175);plt.close(fig);paths.append(file)
    # 3. Model-specific raw negative variance floor months (Mac only).
    floor=df('RISK_MAC_FLAGGED_PORTFOLIOS.csv')
    key='target_month' if 'target_month' in floor.columns else 'month'
    counts=floor.groupby(['model',key]).size().reset_index(name='events')
    labels=counts['model']+' | '+counts[key].astype(str)
    fig,ax=plt.subplots(figsize=(9,5))
    ax.barh(labels,counts.events)
    ax.set_xlabel('Raw non-positive variance forecasts (count)')
    ax.set_title('Observed variance-floor events by model and month')
    for i,c in enumerate(counts.events):ax.text(c+0.04,i,str(c),va='center')
    ax.set_xlim(0,max(4,int(counts.events.max())+1))
    fig.tight_layout();file=figures/'03_raw_variance_floor_events.png';fig.savefig(file,dpi=175);plt.close(fig);paths.append(file)
    # 5. Yearly SHAP feature summary (not causal explanation).
    shp=df('EXPLAIN_MAC_SHAP_YEARLY_GLOBAL.csv')
    if 'feature' in shp.columns and 'avg_month_mean_abs_shap' in shp.columns:
        ranked=shp.groupby('feature')['avg_month_mean_abs_shap'].mean().nlargest(12).sort_values()
        fig,ax=plt.subplots(figsize=(10,6));ax.barh(ranked.index,ranked.to_numpy())
        ax.set_xlabel('Average absolute TreeSHAP contribution')
        ax.set_title('Exploratory global feature attribution (TreeSHAP models only)')
        fig.tight_layout();file=figures/'05_global_tree_shap_features.png';fig.savefig(file,dpi=175);plt.close(fig);paths.append(file)
    # 6. Pre-specified 6-month exploratory confidence intervals; include zero-reference.
    boot=df('RISK_EXPLORATORY_PAIRED_BOOTSTRAP.csv')
    subset=boot.loc[(boot.block_months==6)&(boot.contrast_family=='full25_daily_gaussian')].copy()
    if len(subset)==3:
        fig,ax=plt.subplots(figsize=(10,5))
        labels=(subset.model+' - '+subset.benchmark).tolist()
        xx=np.arange(len(subset))
        val=subset.observed_model_minus_benchmark.to_numpy(float)
        lo=subset.ci95_lower.to_numpy(float);hi=subset.ci95_upper.to_numpy(float)
        # Extreme intervals may have very different magnitudes; keep the numeric values in tables.
        ax.errorbar(val,xx,xerr=np.vstack([val-lo,hi-val]),fmt='o',capsize=4)
        ax.axvline(0,color='0.4',linestyle='--')
        ax.set_yticks(xx,labels);ax.invert_yaxis()
        ax.set_xlabel('Model − benchmark, daily Gaussian score (95% exploratory interval)')
        ax.set_title('Paired 6-month block bootstrap: descriptive, unadjusted')
        fig.tight_layout();file=figures/'06_paired_block_bootstrap_intervals.png'
        fig.savefig(file,dpi=175);plt.close(fig);paths.append(file)
    return [p.name for p in paths]

def run(context):
    p=paths(context);r=p['workspace'];d=p['run_dir'];rep=p['reports'];out=d/'paper_inputs'
    tbl=out/'tables';fig=out/'figures';tbl.mkdir(parents=True,exist_ok=True);fig.mkdir(parents=True,exist_ok=True)
    risk_evaluation=read(rep/'step06_risk_scoring.json');explainability=read(rep/'step07_explainability.json')
    need(risk_evaluation['status']=='PASS_RISK_MAC_SCORING_AND_QA_ONLY' and
         explainability['status']=='PASS_EXPLAIN_MAC_EXPLAINABILITY_ONLY','RISK / EXPLAIN not passed')
    risk_evaluationdata=archive_data(rep/'step06_risk_evidence.zip',RISK_REQUIRED,'RISK_Summaries/')
    explainabilitydata=archive_data(rep/'step07_explainability_evidence.zip',EXPLAIN_REQUIRED,'EXPLAIN_Summaries/')
    for name,data in {**risk_evaluationdata,**explainabilitydata}.items():(tbl/name).write_bytes(data)
    # Include **fresh** baseline Factor Drift files, never silently reuse historical PNGs.
    baseline=read(rep/'step02_factor_drift.json')
    need(baseline.get('status')=='PASS','Mac-native baseline stage did not pass')
    for name,h in baseline.get('freshly_generated_figures_sha256',{}).items():
        file=r/'outputs/figures'/name
        need(file.is_file() and digest(file)==h,'Baseline figure altered: '+name)
        (fig/('baseline_'+name)).write_bytes(file.read_bytes())
    for name in ('factor_drift_monthly.csv','stage3_monthly_oos.csv','stage3_oos_comparison.csv'):
        file=r/'outputs/tables'/name
        need(file.is_file(),'Fresh baseline output missing: '+name)
        (tbl/name).write_bytes(file.read_bytes())
    # Validate all 14 current risk scores; do not import previous run results.
    import pandas as pd
    cur=pd.read_csv(tbl/'RISK_25D_MODEL_COMPARISON.csv')
    need(len(cur)==14 and cur.model.nunique()==14,'Not all 14 risk models supplied')
    charts=plot_all(tbl,fig)
    need(charts,'No paper charts produced')
    report={'status':'PASS_PAPER_INPUTS_GENERATED_NOT_FINAL_PUBLICATION',
        'source_sha256':digest(p['source']),'scientific_source_hash_checks':len(read(r/'public_release/research_code_hashes.json')),
        'model_results':'Current Apple Silicon scoring',
        'tree_models_numerical_status':read(rep/'step04_tuning_decision.json')['tree_models_actual_status'],
        'risk_evaluation_model_count':len(cur),'observed_floor_groups':risk_evaluation['flagged_month_audit']['observed_groups'],
        'explainability_model_year_fits':explainability['model_year_fits'],
        'explainability_original_shap_tolerance_violations':explainability['original_strict_shap_tolerance_violations'],
        'charts':sorted(x.name for x in fig.iterdir()),'table_names':sorted(x.name for x in tbl.iterdir()),
        'no_2026_data':True,'no_paper_auto_rewriting':True,
        'notes':['Historical 2018–2025 evaluation is retrospective and exploratory.',
                 'Model hyperparameters selected on 2012–2017 validation, never re-tuned on 2018–2025.',
                 'Any changed floor month, rank, confidence interval or SHAP limitation must be reflected in final paper.',
                 'Third-party data and authorship/license approval are separate from computational completion.']}
    write(out/'paper_results_manifest.json',report)
    (out/'HOW_TO_USE_THE_RESULTS.md').write_text("""# Research paper results — review package

These summaries and figures were computed by the eight-step research run.
They are observational summaries and do not replace independent review.

Review the 14-model Gaussian Loss table, 14-model GMVP table, 27 bootstrap intervals,
all observed negative-variance floors and SHAP numerical tolerance.
Use them to check the working paper and appendix; source figures must match this run.
The 2018–2025 period is retrospective/exploratory; no 2026 outcomes are included.

Do not push this result ZIP or the private work directory to public GitHub.
""",encoding='utf-8')
    bundle=d/'MAC_PAPER_RESULTS_AND_FIGURES_FOR_REVIEW.zip'
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for file in sorted(out.rglob('*')):
            if file.is_file():z.write(file,file.relative_to(out).as_posix())
        for name in ('step01_data_validation.json','step03_feature_source_audit.json',
                     'step04_tuning_decision.json','step05_forecast_construction.json',
                     'step06_risk_scoring.json','step07_explainability.json'):
            file=rep/name
            need(file.is_file(),'Missing scientific step evidence '+name)
            z.write(file,'evidence/'+name)
        # Step 01 descriptive profiles are aggregate only, not raw returns.
        # Include them so the final paper's Data section can use real Mac QA.
        for name in ('step01_data_profile.json',
                     'step01_data_quality_by_portfolio.csv',
                     'step01_data_quality_by_period.csv'):
            data_quality_file = rep / name
            need(data_quality_file.is_file(), 'Missing Step 01 descriptive QA: '+name)
            z.write(data_quality_file, 'data_quality/'+name)
    write(rep/'step08_paper_inputs.json',{'status':report['status'],'bundle':str(bundle),
         'bundle_sha256':digest(bundle),'figures':charts,'models':len(cur)})
    print('HANDOFF ZIP READY:',bundle,flush=True)

if __name__=='__main__':run(sys.argv[1])
