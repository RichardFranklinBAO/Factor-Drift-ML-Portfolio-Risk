"""Independent reconstruction of TREE validation-only result arithmetic.

No model fitting, no 2018+ panel outcomes, and no LINEAR write-back.
Usage: python -m scripts.step_04_ml_tuning.tree_models.audit_validation --out outputs/nonlinear/audit/TREE_INDEPENDENT_SCORING_AUDIT.json
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]

def check(a:bool,msg:str):
    if not bool(a):raise AssertionError(msg)

def sha(p:Path):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base',type=Path,default=ROOT/'outputs/nonlinear')
    ap.add_argument('--out',type=Path,default=ROOT/'outputs/nonlinear/audit/TREE_INDEPENDENT_SCORING_AUDIT.json')
    z=ap.parse_args(); b=z.base
    forecast=pd.read_csv(b/'forecasts/TREE_VALIDATION_A_ALL_CANDIDATES.csv')
    pairs=pd.read_csv(b/'forecasts/TREE_VALIDATION_AB_SELECTED.csv')
    score=pd.read_csv(b/'tables/TREE_VALIDATION_A_CANDIDATE_SCORES.csv')
    selected=pd.read_csv(b/'tables/TREE_SELECTED_HYPERPARAMETERS.csv')
    summary=pd.read_csv(b/'tables/TREE_VALIDATION_OVERALL_LINEAR_COMPARISON.csv')
    monthly_diff=pd.read_csv(b/'tables/TREE_VALIDATION_PAIRED_MONTHLY_DIFFERENCES.csv')
    train=pd.read_csv(b/'audit/TREE_ANNUAL_FIT_LOG.csv')
    model_config=json.loads((ROOT/'configs/nonlinear/TREE_MODEL_PROTOCOL.json').read_text())
    check(len(forecast)==21600 and len(pairs)==10800,'Forecast counts incorrect')
    check(len(score)==12 and score.groupby('family').size().eq(4).all(),'12 fixed A candidate scores required')
    check(set(selected.family)=={'RF','HistGB','XGB'},'Exactly 3 selection families')
    check(set(forecast.target_month)==set(pd.period_range('2012-01','2017-12',freq='M').astype(str)),'TREE evaluation leaked beyond validation')
    check(not pairs.target_month.str.startswith('2018').any(),'2018+ leakage')
    check((forecast.decision_date < forecast.target_first_day).all(),'Forecast issued after target start')
    check((forecast.training_label_cutoff < forecast.target_first_day).all(),'Training cutoff future')
    check(np.isfinite(forecast[['prediction_variance','target_variance','qlike']].to_numpy()).all(),'Nonfinite scoring')
    check((forecast.prediction_variance >= 1e-10).all(),'Floor violation')
    check(forecast.was_clipped.sum()==0 and pairs.was_clipped.sum()==0,'Clipping mismatch')
    check(len(train)==90,'Expected 72 A fit logs and 18 B fit logs')
    check(train.last_completed_training_target_month.eq(train.training_label_cutoff.str.slice(0,4)+'-12').all(),'Fit target after cutoff')
    check(train.groupby(['family','featureset','candidate']).size().eq(6).all(),'Annual refit counts')
    check((train.fit_at_january.str.slice(0,4).astype(int)-train.last_completed_training_target_month.str.slice(0,4).astype(int)).eq(1).all(),'Annual fit chronology')
    check((train.n_training_months==144+12*(train.fit_at_january.str[:4].astype(int)-2012)).all(),'Expanding history wrong')
    check(train.loc[train.featureset=='A','n_predictors'].eq(10).all() and train.loc[train.featureset=='B','n_predictors'].eq(12).all(),'A/B feature counts incorrect')
    eps=1e-10
    recomputed=[]
    for (family,candidate), data in forecast.groupby(['family','candidate'],sort=True):
        check(len(data)==1800 and data.target_month.nunique()==72,'Candidate not full 2012-2017')
        qlike=np.log(data.prediction_variance.to_numpy(float))+data.target_variance.to_numpy(float)/data.prediction_variance.to_numpy(float)
        check(np.max(np.abs(data.qlike.to_numpy(float)-qlike))<5e-12,'Raw QLIKE mismatch')
        grouped=pd.DataFrame({'m':data.target_month,'q':qlike,'err':np.abs(data.target_variance.to_numpy()-data.prediction_variance.to_numpy()),'err2':(data.target_variance.to_numpy()-data.prediction_variance.to_numpy())**2}).groupby('m')
        meanq=float(grouped.q.mean().mean()); mae=float(grouped.err.mean().mean()); mse=float(grouped.err2.mean().mean())
        existing=score.loc[(score.family==family)&(score.candidate==candidate)].iloc[0]
        check(abs(meanq-existing.qlike_month_equal)<5e-12,f'{candidate}: QLIKE mismatch')
        check(abs(mae-existing.mae_month_equal)<1e-15,f'{candidate}: MAE mismatch')
        check(abs(mse-existing.mse_month_equal)<1e-17,f'{candidate}: MSE mismatch')
        recomputed.append({'family':family,'candidate':candidate,'recomputed_qlike':meanq})
    for family in ('RF','HistGB','XGB'):
        sorted_family=score[score.family==family].sort_values(['qlike_month_equal','candidate'])
        winner=sorted_family.iloc[0].candidate
        check(winner==selected.set_index('family').loc[family,'selected_A_candidate'],f'{family} selected different candidate')
        a=pairs[(pairs.family==family)&(pairs.featureset=='A')].sort_values(['target_month','portfolio_order']).reset_index(drop=True)
        bpred=pairs[(pairs.family==family)&(pairs.featureset=='B')].sort_values(['target_month','portfolio_order']).reset_index(drop=True)
        cols=['target_month','portfolio_order','decision_date','target_first_day','target_variance','training_label_cutoff','refit_year','hyperparameters_json']
        check(a[cols].equals(bpred[cols]),f'{family} A/B rows or parameters differ')
        check(len(a)==1800 and len(bpred)==1800,f'{family} A/B forecast counts differ')
        check(a.candidate.nunique()==bpred.candidate.nunique()==1 and a.candidate.iloc[0]==winner==bpred.candidate.iloc[0],f'{family} A/B not A selected')
    # Verify paired monthly difference without relying on models or auto-computed score file.
    comp={}
    for label in ('RF','HistGB','XGB'):
        for feat in ('A','B'):
            d=pairs[(pairs.family==label)&(pairs.featureset==feat)].copy()
            d['q_indep']=np.log(d.prediction_variance)+d.target_variance/d.prediction_variance
            comp[f'{label}-{feat}']=d.groupby('target_month').q_indep.mean().sort_index()
    linear_models=pd.read_csv(ROOT/'outputs/nonlinear/forecasts/LINEAR_VALIDATION_ALL_CANDIDATES.csv')
    for label, cand in [('Ridge-FullA','Ridge_FullA[alpha=10]'),('HAR-Ridge','HAR_Ridge[alpha=0.1]'),('EWMA40','EWMA40')]:
        d=linear_models[linear_models.candidate==cand].copy()
        check(len(d)==1800,'Frozen LINEAR comparator missing')
        d['q_indep']=np.log(d.prediction_variance)+d.target_variance/d.prediction_variance
        comp[label]=d.groupby('target_month').q_indep.mean().sort_index()
    spec={
        'H1_primary_XGB-A_minus_Ridge-FullA':('XGB-A','Ridge-FullA'),
        'H2_primary_XGB-B_minus_XGB-A':('XGB-B','XGB-A'),
        'H2_secondary_RF-B_minus_RF-A':('RF-B','RF-A'),
        'H2_secondary_HistGB-B_minus_HistGB-A':('HistGB-B','HistGB-A'),
        'context_XGB-A_minus_EWMA40':('XGB-A','EWMA40'),
        'context_XGB-A_minus_HAR-Ridge':('XGB-A','HAR-Ridge'),
    }
    diffs={}
    for key,(a,b) in spec.items():
        independent=comp[a].to_numpy()-comp[b].to_numpy()
        check(np.max(np.abs(independent-monthly_diff[key].to_numpy()))<5e-12,f'Paired {key} monthly mismatch')
        diffs[key]=float(independent.mean())
    for i in summary.itertuples():
        check(abs(float(comp[i.model_name].mean())-i.qlike)<5e-12,'Final comparison score mismatch')
    report={
        'status':'PASS','scope':'2012-2017 validation/model-selection descriptive only',
        'n_original_candidate_forecasts':len(forecast), 'n_AB_selected_forecasts':len(pairs),
        'n_A_candidates':len(score),'n_annual_fits':len(train),
        'frozen_LINEAR_comparators_loaded_from_existing_csv':True,
        'A_selection_correct_for_each_of_three_families':True,
        'all_A_B_rows_and_hyperparameters_identical_within_family':True,
        'monthly_paired_differences_recomputed_independently':diffs,
        'recomputed_A_scores':recomputed,
        'n_clipped_A':int(forecast.was_clipped.sum()), 'n_clipped_B':int(pairs[pairs.featureset=='B'].was_clipped.sum()),
        'latest_target_month_loaded_for_TREE':'2017-12',
        'original_FEATURE_panel_hash':sha(ROOT/'outputs/nonlinear/tables/FEATURE_ML_PANEL.csv'),
        'protocol_hash':sha(ROOT/'configs/nonlinear/TREE_MODEL_PROTOCOL.json'),
        'never_treat_as_confirmatory':True,
    }
    z.out.parent.mkdir(parents=True,exist_ok=True)
    z.out.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'recomputed_A_scores'},indent=2))

if __name__=='__main__':main()
