"""Repeatable real-source integrity and look-ahead checks for Stage-1 outputs.

Requires original official ZIP because it is not redistributed in GitHub/this archive.
Run: python -m scripts.step_02_factor_drift.baselines.verify_official --zip /path/to/ZIP
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.data.load_french import parse_official_zip
from src.eval.walk_forward import covariance_at, score_forecast, EvalConfig, METHODS

ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', type=Path, required=True)
    ap.add_argument('--output', type=Path, default=ROOT / 'outputs')
    args = ap.parse_args()
    panel, meta = parse_official_zip(args.zip)
    sample = panel.loc['2000-01-01':'2025-12-31']
    reports, tables = args.output/'reports', args.output/'tables'
    qa = json.loads((reports/'data_qa.json').read_text())
    frozen = json.loads((reports/'frozen_k.json').read_text())
    month = pd.read_csv(tables/'monthly_oos_detail.csv')
    baseline = pd.read_csv(tables/'baseline_oos.csv')
    tuning = pd.read_csv(tables/'validation_k_tuning.csv')
    cfg=EvalConfig()
    checks = {}
    checks['zip_hash_matches_qa'] = qa['source']['zip_sha256'] == meta['zip_sha256']
    checks['valid_qa_pass'] = qa['status']=='PASS' and qa['missing_cells_sample']==0
    checks['validation_ends_before_test'] = pd.Timestamp(frozen['only_data_through']) < pd.Timestamp(cfg.test_start)
    checks['frozen_k_in_candidate_list'] = frozen['chosen_k'] in list(cfg.candidate_k)
    means=tuning.groupby('k').mean_gaussian_loss.mean()
    checks['k_matches_archived_validation'] = int(means.idxmin()) == int(frozen['chosen_k'])
    checks['monthly_rows_96x4'] = len(month)==96*4 and month['period'].nunique()==96
    checks['exact_methods'] = set(month['method'])==set(METHODS)
    checks['all_2018_2025_months'] = set(month['period']) == set(str(m) for m in pd.period_range('2018-01','2025-12',freq='M'))
    checks['n_days_2011_each_method'] = month.groupby('method')['n_days'].sum().eq(2011).all()
    checks['no_prediction_same_day_or_later'] = bool((pd.to_datetime(month['as_of']) < pd.to_datetime(month['first_oos'])).all())
    checks['as_of_is_previous_observed_trading_day'] = all(
        sample.index[sample.index < pd.Timestamp(r.first_oos)][-1] == pd.Timestamp(r.as_of)
        for r in month.itertuples(index=False)
    )
    checks['summary_44_rows'] = len(baseline)==4*(1+2+8)
    checks['full_scope_days_2011_each_method'] = baseline.query("scope == 'full_2018_2025'")['n_days'].eq(2011).all()
    # Confirm previously published monthly scores, recalculated from official returns.
    check_months=['2018-01','2020-04','2025-12']
    max_recompute_err = 0.0
    max_diff_future_mutated = 0.0
    for period in check_months:
        rows=month[month.period==period]
        asof=pd.Timestamp(rows.as_of.iloc[0])
        frozen_cov=covariance_at(sample,asof,k=frozen['chosen_k'],config=cfg)
        mutated=sample.copy()
        ix=mutated.index > asof
        # Extreme, deterministic future-path stress test; must not affect dated predictions.
        mutated.loc[ix,:]= mutated.loc[ix,:]*150 + 0.77
        stress_cov=covariance_at(mutated,asof,k=frozen['chosen_k'],config=cfg)
        for method in METHODS:
            gap=float(np.max(np.abs(stress_cov[method]-frozen_cov[method])))
            max_diff_future_mutated=max(max_diff_future_mutated,gap)
            assert gap<1e-14, f'Future data changed {period} {method}'
            recorded=rows[rows.method==method].iloc[0]
            scores=score_forecast(frozen_cov[method],sample.loc[period].to_numpy())
            for metric in ['loss_sum','predict_variance_sum','realized_squared_sum']:
                err=abs(scores[metric]-float(recorded[metric]))
                max_recompute_err=max(max_recompute_err,err)
                assert err<1e-8, f'Discrepancy in {period} {method} {metric}'
    checks['actual_official_months_scores_recompute'] = max_recompute_err < 1e-8
    checks['future_extreme_mutation_no_lookahead'] = max_diff_future_mutated < 1e-14
    summary = {
        'status':'PASS' if all(checks.values()) else 'FAIL',
        'checks':{k:bool(v) for k,v in checks.items()},
        'n_checks':len(checks),'passed_checks':sum(bool(v) for v in checks.values()),
        'real_source_zip_sha256':meta['zip_sha256'],
        'confirmed_asof_examples': [{'oos_month':p,'as_of':month.loc[month.period==p,'as_of'].iloc[0]} for p in check_months],
        'max_covariance_difference_when_future_returns_mutated':max_diff_future_mutated,
        'max_recomputed_score_absolute_difference':max_recompute_err,
        'disclaimer':'This verifies implementation chronology and reproducibility; it does not establish model superiority or statistical significance.'
    }
    reports.mkdir(parents=True,exist_ok=True)
    (reports/'official_integration_checks.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    if not all(checks.values()):
        raise RuntimeError('OFFICIAL INTEGRATION CHECK FAILED')

if __name__=='__main__':
    main()
