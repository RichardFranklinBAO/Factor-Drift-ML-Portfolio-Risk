#!/usr/bin/env python3
"""Isolated native-Mac RISK risk evaluation of an already audited FORECAST private run.

DOES NOT refit, retune, use Docker, edit the research checkout, or push GitHub.
Preserves the scientific RISK scoring, optimizer, bootstrap and independent audit;
adapts only private input file identities and flags all actually observed floor months.
All reports in this mode are exploratory and do NOT certify Linux reproduction.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import zipfile

EXPECTED_FF25 = '820936bd308756c3f66afbb211c9a2a929fed5f8fcf6253fc8a1dfbe2f7c7276'
EXPECTED_PAN = '375d06b62ef151189ff32d3a81aa1cc414d1e607ebe134506f4a22ca14338fb3'
FORECAST_FILES = [
    'FORECAST_COMMON_LW_CORRELATIONS.npy',
    'FORECAST_COMMON_LW_CORRELATIONS_METADATA.csv',
    'FORECAST_COMMON_LW_NUMERICAL_QA.csv',
    'FORECAST_COVARIANCE_MATRICES_2018_2025.npy',
    'FORECAST_COVARIANCE_MATRICES_METADATA.csv',
    'FORECAST_FROZEN_ORIGINAL_COMPARATORS.npy',
    'FORECAST_FROZEN_ORIGINAL_COMPARATORS_METADATA.csv',
    'FORECAST_MARGINAL_FORECASTS_2018_2025.csv',
]
EVIDENCE_FILES = [
    'RISK_MARGINAL_MODEL_COMPARISON.csv',
    'RISK_25D_MODEL_COMPARISON.csv',
    'RISK_FIXED_EW_MODEL_COMPARISON.csv',
    'RISK_GMVP_COST_SENSITIVITY.csv',
    'RISK_EXPLORATORY_PAIRED_BOOTSTRAP.csv',
    'RISK_MAC_FLAGGED_PORTFOLIOS.csv',
    'RISK_MAC_FLAGGED_MONTH_ATTRIBUTION.csv',
    'RISK_MAC_FLAGGED_SUMMARY.json',
    'RISK_SCORE_SUMMARY.json',
    'RISK_SYNTHETIC_PREFLIGHT.json',
    'RISK_GAUSSIAN_STABILITY_AUDIT.json',
    'RISK_GMVP_INDEPENDENT_AUDIT.json',
    'RISK_MAC_PAPER_RESULTS_DRAFT.md',
]


def require(cond, text):
    if not cond:
        raise ValueError(text)


def sha(p: Path):
    h = hashlib.sha256()
    with p.open('rb') as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def js(p):
    return json.loads(p.read_text(encoding='utf-8'))


def write_json(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def stage(src, dest):
    require(src.is_file(), 'Missing source artifact: ' + str(src))
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)


def reconstruct_forecasting_floor_audit(forecast_file: Path, dest: Path, expected_events):
    """Restore the FORECAST floor audit solely from its already-hashed predictions.

    Uses exactly the historical release reconstruction column order and
    float formatting. Neither fit, protocol nor FORECAST source data is changed.
    """
    import numpy as np
    import pandas as pd

    pred = pd.read_csv(forecast_file)
    cols = ['model', 'target_month', 'portfolio_id', 'portfolio_order',
            'decision_date', 'refit_year', 'prediction_variance_raw',
            'prediction_variance', 'was_nonpositive_raw', 'was_clipped']
    require(all(c in pred.columns for c in cols), 'FORECAST source forecast missing floor audit columns')
    require(len(pred) == 28800, 'FORECAST source forecast row count invalid')
    flags = pred.loc[pred.was_clipped.astype(bool), cols].copy()
    require(len(flags) == 7 and flags.was_nonpositive_raw.astype(bool).all(),
            'Expected seven raw-nonpositive Mac floor events')
    require(np.isfinite(flags.prediction_variance_raw.to_numpy(float)).all(),
            'Raw floor predictions must be finite')
    actual = sorted((r.model, r.target_month, r.portfolio_id,
                     float(r.prediction_variance_raw)) for r in flags.itertuples())
    expected = sorted((e['model'], e['target_month'], e['portfolio_id'],
                       float(e['prediction_variance_raw'])) for e in expected_events)
    require(len(actual) == len(expected) and
            all(a[:3] == b[:3] and np.isclose(a[3], b[3], atol=1e-14, rtol=0)
                for a,b in zip(actual, expected)),
            'Restored floor audit does not reconcile to approved Mac FORECAST QA')
    dest.parent.mkdir(parents=True, exist_ok=True)
    flags.to_csv(dest, index=False, float_format='%.17g')
    check = pd.read_csv(dest)
    require(len(check)==7 and sorted(zip(check.model,check.target_month,check.portfolio_id)) ==
            sorted((e['model'],e['target_month'],e['portfolio_id']) for e in expected_events),
            'Saved floor audit file does not match FORECAST QA')
    return {'rows': 7, 'sha256': sha(dest), 'source': 'FORECAST hashed Mac forecast'}


def choose_fresh_workdir(work: Path) -> tuple[Path,bool]:
    """Never touch an existing experiment; choose a separate retry directory."""
    if not work.exists():
        return work, False
    for i in range(2, 100):
        candidate = work.with_name(f'{work.name}_attempt_{i:02d}')
        if not candidate.exists():
            return candidate, True
    raise ValueError('Cannot allocate safe new RISK private workdir (99 attempts)')


def run_step(step, cmd, *, cwd, logfile, env):
    with logfile.open('a', encoding='utf-8') as f:
        f.write('\n=== ' + step + ' ===\nCOMMAND: ' + ' '.join(cmd) + '\n')
        f.flush()
        r = subprocess.run(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT, text=True)
        f.write('EXIT_CODE=' + str(r.returncode) + '\n')
    require(r.returncode == 0, f'{step}: exit={r.returncode}; see {logfile}')


def flag_groups(events):
    c = Counter((e['model'], e['target_month']) for e in events)
    return [{'model': m, 'month': month, 'n_floored': n}
            for (m, month), n in sorted(c.items())]


def dynamic_flags(out, source_events):
    """Post-hoc flags from saved actual observations, no exclusions or retuning."""
    import numpy as np
    import pandas as pd
    v = pd.read_csv(out/'RISK_MARGINAL_PER_PORTFOLIO.csv')
    alerts = v.loc[v.was_clipped.astype(bool)].copy()
    assert len(alerts) == 7, 'Expected seven actual Mac floor events'
    expected = sorted((e['model'], e['target_month'], e['portfolio_id']) for e in source_events)
    got = sorted(zip(alerts.model, alerts.target_month, alerts.portfolio_id))
    require(expected == got, 'RISK floor-event identity differs from FORECAST report')
    require(np.allclose(alerts.prediction_variance.to_numpy(float), 1e-10, rtol=0, atol=1e-18),
            'Mac clipping floor must be exactly 1e-10')
    require(np.allclose(alerts.qlike.to_numpy(float),
                        np.log(1e-10) + alerts.target_variance.to_numpy(float)/1e-10,
                        rtol=1e-12, atol=1e-7), 'Flagged QLIKE arithmetic inconsistent')
    alerts[['model','target_month','portfolio_id','portfolio_order','prediction_variance_raw',
            'prediction_variance','target_variance','qlike','was_clipped']].to_csv(
        out/'RISK_MAC_FLAGGED_PORTFOLIOS.csv', index=False, float_format='%.17g')
    marginal = pd.read_csv(out/'RISK_MARGINAL_MONTHLY.csv')
    full = pd.read_csv(out/'RISK_25D_GAUSSIAN_MONTHLY.csv')
    m = marginal.pivot(index='target_month', columns='model', values='qlike')
    f = full.pivot(index='month', columns='model', values='loss_sum')
    n = full.groupby('month').n_days.first()
    rows = []
    for g in flag_groups(source_events):
        model, month = g['model'], g['month']
        benchmarks = ['HAR_Ridge','EWMA40'] if model == 'Ridge_FullA' else ['XGB-B','EWMA40']
        for benchmark in benchmarks:
            for family, table in [('marginal_qlike', m), ('full25_gaussian_monthly_loss', f)]:
                d = table[model] - table[benchmark]
                full_val = float(d.mean()) if family == 'marginal_qlike' else float(d.sum()/n.sum())
                without_val = (float(d.drop(month).mean()) if family == 'marginal_qlike' else
                               float(d.drop(month).sum()/n.drop(month).sum()))
                rows.append(dict(model=model, month=month, n_floored=g['n_floored'],
                                 benchmark=benchmark, metric=family,
                                 flagged_month_signed_difference=float(d.loc[month]),
                                 full_period_model_minus_benchmark=full_val,
                                 posthoc_excluding_this_month=without_val,
                                 descriptive_not_primary=True))
    pd.DataFrame(rows).to_csv(out/'RISK_MAC_FLAGGED_MONTH_ATTRIBUTION.csv',
                              index=False, float_format='%.17g')
    flags = dict(status='PASS_MAC_OBSERVED_FLOOR_ACCOUNTING', n_clipped=len(alerts),
                 observed_groups=flag_groups(source_events),
                 historical_groups=[{'model':'Ridge_FullA','month':'2020-06','n_floored':3},
                                    {'model':'XGB-A','month':'2023-04','n_floored':4}],
                 differs_from_historical=(flag_groups(source_events)!=[{'model':'Ridge_FullA','month':'2020-06','n_floored':3},
                         {'model':'XGB-A','month':'2023-04','n_floored':4}]),
                 no_events_removed=True, no_retuning=True,
                 note='All observed Mac floor months must enter the revised paper; Linux-only narratives cannot be reused.')
    write_json(out/'RISK_MAC_FLAGGED_SUMMARY.json', flags)
    return flags


def score_comparison(out, root):
    """Compare only displayed model metrics; never demand false Mac/Linux equality."""
    import pandas as pd
    selected = [
        ('RISK_25D_MODEL_COMPARISON.csv', 'model', ['mean_daily_gaussian_loss','mean_daily_equalweight_score','rank_gaussian_loss']),
        ('RISK_MARGINAL_MODEL_COMPARISON.csv', 'model', ['qlike','n_clipped']),
        ('RISK_GMVP_COST_SENSITIVITY.csv', 'method', ['annualized_realized_vol_gross','cagr_net']),
    ]
    result = {}
    for fname, key, fields in selected:
        src = root/'outputs/nonlinear/risk_evaluation'/fname
        dest = out/fname
        if not src.is_file():
            result[fname] = dict(historical_table_present=False)
            continue
        aa = pd.read_csv(src)
        bb = pd.read_csv(dest)
        key_fields = [key]
        if fname == 'RISK_GMVP_COST_SENSITIVITY.csv':
            key_fields.append('total_cost_bps_per_side')
        if aa.duplicated(key_fields).any() or bb.duplicated(key_fields).any():
            result[fname] = dict(error='Duplicate comparison keys')
            continue
        j = aa.merge(bb, on=key_fields, suffixes=('_historic','_mac'), validate='one_to_one')
        cols = {}
        for field in fields:
            k1, k2 = field+'_historic', field+'_mac'
            if k1 in j and k2 in j:
                diffs = j[k2]-j[k1]
                ix = abs(diffs).idxmax()
                cols[field] = dict(max_abs_difference=float(abs(diffs).max()),
                                   at=dict((k, str(j.loc[ix,k])) for k in key_fields),
                                   historical=float(j.loc[ix,k1]), mac=float(j.loc[ix,k2]))
        result[fname] = dict(historical_table_present=True,
                             matched_rows=len(j), historical_rows=len(aa), mac_rows=len(bb), metrics=cols)
    return result


def make_mac_results_draft(out, flags, comparison):
    """Draft machine-derived Mac result table only; not manuscript approval."""
    import pandas as pd
    marginal = pd.read_csv(out/'RISK_MARGINAL_MODEL_COMPARISON.csv')
    full = pd.read_csv(out/'RISK_25D_MODEL_COMPARISON.csv')
    gmvp = pd.read_csv(out/'RISK_GMVP_COST_SENSITIVITY.csv')
    gmvp = gmvp.loc[gmvp.total_cost_bps_per_side.eq(10)].copy()
    lines = [
        '# Mac-native RISK empirical outcomes — DRAFT research evidence', '',
        '## Study scope', '',
        'FF25 2018–2025 is a retrospectively inspected evaluation period (96 months, 2,011 days).',
        'The original frozen algorithms and hyperparameters were used with Apple Silicon native XGBoost predictions.',
        'The full set of actual 2018–2025 outcomes is used here for evaluation only, not model tuning.',
        'These numbers are NOT Linux-exact paper reproduction and are NOT a newly sealed holdout.', '',
        '## Month-equal marginal variance QLIKE (lower is better)', '',
        '| Model | Mac QLIKE | Clipped events |', '|---|---:|---:|',
    ]
    for r in marginal.sort_values('qlike').itertuples():
        lines.append(f'| {r.model} | {r.qlike:.6f} | {int(r.n_clipped)} |')
    lines += ['', '## 25-dimensional daily Gaussian covariance loss (lower is better)', '',
              '| Model | Mac mean daily loss | Rank |', '|---|---:|---:|']
    for r in full.sort_values('mean_daily_gaussian_loss').itertuples():
        lines.append(f'| {r.model} | {r.mean_daily_gaussian_loss:,.6f} | {int(r.rank_gaussian_loss)} |')
    lines += ['', '## Hypothetical monthly rebalanced GMVP — 10 bps per side', '',
              '| Model | Gross realized volatility (%) | Net CAGR (%) |', '|---|---:|---:|']
    for r in gmvp.sort_values('annualized_realized_vol_gross').itertuples():
        lines.append(f'| {r.method} | {100*r.annualized_realized_vol_gross:.4f} | {100*r.cagr_net:.4f} |')
    lines += ['', '## Mac floor events — must supersede frozen historical flagged-month narrative', '',
              '| Model | Month | Negative raw forecasts |', '|---|---|---:|']
    for rec in flags['observed_groups']:
        lines.append(f"| {rec['model']} | {rec['month']} | {rec['n_floored']} |")
    lines += ['', 'Historical Linux configuration had XGB-A: four forecasts in 2023-04 and zero in 2022-10.',
              'Mac has XGB-A: three forecasts in 2023-04 and one in 2022-10.',
              'All seven Mac events remain in the primary analysis, with no removal or retuning.', '',
              '## What remains uncertain', '',
              '- XGBoost CPU/architecture differences are documented, but exact underlying cause is not established.',
              '- Model rankings, floor-event attribution, magnitude of losses and inferred comparisons must be updated from Mac tables.',
              '- Paired bootstrap intervals are exploratory and conditional on observed fitted models/portfolio paths.',
              '- FF25 are academic constructed portfolios; GMVP economics are illustrative, not implementable trading P&L.',
              '- No EXPLAIN explainability, REPORT paper claim audit, rights review or GitHub publication was approved here.', '',
              '## Technical verification', '',
              'RISK original core evaluates the unchanged 12 marginal models and 14 full covariance models.',
              'Input SHA256 values were adapted in a private isolated copy only, and three observed Mac floor months were explicitly used.',
              'Use BC_RISK_Mac_Report.json for exact historic-vs-Mac differences and independent numerical audit evidence.',
    ]
    (out/'RISK_MAC_PAPER_RESULTS_DRAFT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--forecasting-report', required=True, type=Path)
    parser.add_argument('--workdir', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    parser.add_argument('--log', required=True, type=Path)
    parser.add_argument('--evidence-zip', required=True, type=Path)
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    source = args.source.expanduser().resolve()
    forecasting = args.forecasting_report.expanduser().resolve()
    work = args.workdir.expanduser().resolve()
    report = args.report.expanduser().resolve()
    log = args.log.expanduser().resolve()
    evidence = args.evidence_zip.expanduser().resolve()
    data = dict(status='FAIL_RISK_MAC', purpose='Native-Mac RISK scoring and paper-impact evaluation without model refitting',
                github_modified=False, original_research_configs_modified=False,
                original_method_changed=False, user_elected_platform_specific_revised_paper=True,
                started_utc=datetime.now(timezone.utc).isoformat())
    try:
        require(root.is_dir() and (root/'src/nonlinear/risk_evaluation/evaluate.py').is_file(), 'Wrong project root')
        require(source.is_file() and sha(source)==EXPECTED_FF25, 'FF25 source identity mismatch')
        require(forecasting.is_file(), 'FORECAST report not found')
        require(work!=root and root not in work.parents and work not in root.parents,
                'RISK workdir must be OUTSIDE repository')
        work, retried = choose_fresh_workdir(work)
        data['workdir_auto_renamed_to_avoid_collision'] = retried
        data['effective_private_workdir'] = str(work)
        require(all(root not in p.parents and p != root for p in (report,log,evidence)),
                'RISK report/log/evidence must be outside repository')
        old = js(forecasting)
        require(old['status']=='PASS_FORECAST_MAC_CONSTRUCTION_ONLY', 'Mac FORECAST construction has not passed')
        require(old['forecasting_independent_qa']['status']=='PASS_FORECAST_MAC_CONSTRUCTION_ONLY', 'FORECAST independent numerical QA failed')
        require(old['forecasting_summary']['source_zip_sha256']==EXPECTED_FF25, 'FORECAST used different source')
        require(old['forecasting_independent_qa']['n_clipped_mac']==7, 'FORECAST event count changed')
        require(old['forecasting_summary']['n_hybrid_covariances']==1152 and old['forecasting_summary']['n_marginal_rows']==28800,
                'FORECAST input count invalid')
        require(old.get('original_configs_modified') is False and old.get('model_methods_changed') is False,
                'FORECAST reports modifications to scientific methods/configs')
        inventory = js(root/'public_release/research_code_hashes.json')
        require(len(inventory)==69, 'Frozen source hash inventory size incorrect')
        require(all((root/p).is_file() and sha(root/p)==h for p,h in inventory.items()),
                'Research code/config freeze differs from approved source')
        srcpanel = root/'outputs/nonlinear/tables/FEATURE_ML_PANEL.csv'
        require(srcpanel.is_file() and sha(srcpanel)==old['forecasting_summary']['panel_sha256'],
            'Mac FEATURE panel differs from verified FORECAST provenance')
        forecastingsrc = Path(old['private_outputs_directory']).expanduser().resolve()
        require(forecastingsrc.is_dir() and root not in forecastingsrc.parents, 'FORECAST private outputs missing/outside-private check failed')
        require(sha(forecastingsrc/'forecasts/FORECAST_MARGINAL_FORECASTS_2018_2025.csv') ==
                old['forecasting_summary']['file_sha256']['FORECAST_MARGINAL_FORECASTS_2018_2025.csv'],
                'FORECAST forecast differs from audited run')
        events = old['forecasting_independent_qa']['raw_nonpositive_events']
        require(len(events)==7, 'Seven Mac FORECAST events not found')
        for baseline in ('stage3_monthly_oos.csv', 'stage3_oos_comparison.csv'):
            require((root/'outputs/tables'/baseline).is_file(),
                    'Missing earlier Stage 3 comparator in project checkout: '+baseline)
        groups=flag_groups(events)
        require(sum(g['n_floored'] for g in groups)==7 and
                next((g['n_floored'] for g in groups if g['model']=='Ridge_FullA' and g['month']=='2020-06'),0)==3 and
                sum(g['n_floored'] for g in groups if g['model']=='XGB-A')==4 and
                all(g['model'] in {'Ridge_FullA','XGB-A'} for g in groups),
                'Mac FORECAST produced a new floor-event count or model; requires scientific review')

        # Build a private isolated workspace with the UNMODIFIED original Python source.
        work.mkdir(parents=True, exist_ok=False)
        out = work/'outputs/nonlinear/risk_evaluation'
        stage(srcpanel, work/'outputs/nonlinear/tables/FEATURE_ML_PANEL.csv')
        for filename in FORECAST_FILES:
            ss = forecastingsrc/'forecasts'/filename
            require(sha(ss)==old['forecasting_summary']['file_sha256'][filename],
                    'FORECAST forecast hash changed: '+filename)
            stage(ss, work/'outputs/nonlinear/forecasts'/filename)
        data['forecasting_floor_audit_reconstruction'] = reconstruct_forecasting_floor_audit(
            work/'outputs/nonlinear/forecasts/FORECAST_MARGINAL_FORECASTS_2018_2025.csv',
            work/'outputs/nonlinear/audit/FORECAST_FLOOR_EVENTS.csv', events)
        stage(root/'configs/nonlinear/FORECAST_PROTOCOL_LOCK.json',
              work/'configs/nonlinear/FORECAST_PROTOCOL_LOCK.json')
        for fname in ['stage3_monthly_oos.csv','stage3_oos_comparison.csv']:
            stage(root/'outputs/tables'/fname, work/'outputs/tables'/fname)
        oldlock = js(root/'configs/nonlinear/RISK_SCORE_PROTOCOL_LOCK.json')
        require(oldlock['protocol_id']=='RISK-LOCKED-BEFORE-SCORING', 'Unexpected research scoring protocol')
        require(oldlock['floor']==1e-10 and oldlock['bootstrap']['draws']==5000,
                'Original RISK science specification changed')
        lock = json.loads(json.dumps(oldlock))
        for k, rel in lock['input_paths_relative'].items():
            lock['source_sha256'][k]=sha(work/rel)
        # FF25_RAW stays the historically frozen original source identity.
        require(lock['source_sha256']['FF25_raw']==EXPECTED_FF25,'FF25 raw protocol changed')
        lock['flagged_events'] = flag_groups(events)
        write_json(work/'configs/nonlinear/RISK_SCORE_PROTOCOL_LOCK.json', lock)
        sha_differences = {k: dict(historical=oldlock['source_sha256'][k],mac=lock['source_sha256'][k])
                           for k in lock['source_sha256'] if oldlock['source_sha256'][k]!=lock['source_sha256'][k]}
        data['temporary_input_identity_changes'] = sha_differences
        data['actual_floor_months'] = lock['flagged_events']
        data['private_workdir'] = str(work)
        env = dict(os.environ)
        env.update(PYTHONPATH=str(root)+os.pathsep+env.get('PYTHONPATH',''),
                   PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',
                   MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
        report.parent.mkdir(parents=True,exist_ok=True)
        log.parent.mkdir(parents=True,exist_ok=True)
        log.write_text('Native-Mac RISK; no Docker; no LINEAR/TREE/FORECAST refitting; original code untouched.\n'
                       'FORECAST Mac XGB-A floor events now include October 2022; historical hardcoded narrative is NOT valid.\n', encoding='utf-8')
        steps=[
            ('RISK synthetic numerical preflight', [sys.executable,'-m','src.nonlinear.risk_evaluation.preflight','--zip',str(source)]),
            ('RISK marginal, 25D and GMVP scoring', [sys.executable,'-m','src.nonlinear.risk_evaluation.evaluate','--zip',str(source)]),
            ('RISK exploratory paired bootstrap', [sys.executable,'-c',
              'from pathlib import Path;from src.nonlinear.risk_evaluation.inference import inference;'
              'print(inference(Path.cwd(),Path("outputs/nonlinear/risk_evaluation")).to_string(index=False))']),
            ('RISK independent scorer and GMVP accounting audit',
             [sys.executable,'-m','src.nonlinear.risk_evaluation.audit','--zip',str(source)]),
        ]
        for label, cmd in steps:
            print('RUN:',label,flush=True)
            run_step(label,cmd,cwd=work,logfile=log,env=env)
            if label == 'RISK synthetic numerical preflight':
                import pandas as pd
                synthetic = pd.read_csv(out/'RISK_SYNTHETIC_PREFLIGHT.csv')
                require(len(synthetic)==10*len(lock['flagged_events']),
                        'Synthetic preflight did not test every actual Mac flagged covariance')
                pre_audit=js(out/'RISK_SYNTHETIC_PREFLIGHT.json')
                old_count=pre_audit['n_flagged_matrices']
                pre_audit.update(n_flagged_matrices=len(lock['flagged_events']),
                                 historical_source_hardcoded_count=old_count,
                                 mac_metadata_correction_only=True)
                write_json(out/'RISK_SYNTHETIC_PREFLIGHT.json',pre_audit)
        flags=dynamic_flags(out,events)
        score=js(out/'RISK_SCORE_SUMMARY.json')
        pre=js(out/'RISK_SYNTHETIC_PREFLIGHT.json')
        gauss=js(out/'RISK_GAUSSIAN_STABILITY_AUDIT.json')
        gmvp=js(out/'RISK_GMVP_INDEPENDENT_AUDIT.json')
        # Original audit inherited the two historical months as *narrative* metadata.
        # Correct that report field to three Mac months without touching its numerical audits.
        original_audit_months=gauss['floor_event_months_preserved']
        gauss.update(floor_event_months_preserved=sorted({e['target_month'] for e in events}),
                     historical_source_hardcoded_months=original_audit_months,
                     mac_metadata_correction_only=True)
        write_json(out/'RISK_GAUSSIAN_STABILITY_AUDIT.json',gauss)
        require(score['status']=='RISK_SCORE_CONSTRUCTION_PASS' and
                score['full_daily_rows']==14*2011 and score['marginal_rows']==28800 and
                score['gmvp_daily_rows']==14*2011 and score['n_months']==96,
                'RISK score output sample/protocol incomplete')
        require(gauss['status']=='PASS' and gmvp['status']=='PASS' and
                pre['status']=='PASS_SYNTHETIC_PRE_SCORE',
                'RISK independent Gaussian / GMVP / synthetic audit failed')
        require(flags['n_clipped']==7 and flags['observed_groups']==lock['flagged_events'],
                'Mac floor events not consistently carried into RISK')
        comparison=score_comparison(out,root)
        make_mac_results_draft(out,flags,comparison)
        data.update(status='PASS_RISK_MAC_SCORING_AND_QA_ONLY',
                    risk_evaluation_summary=score,risk_evaluation_synthetic_preflight=pre,
                    risk_evaluation_gaussian_independent_audit=gauss,
                    risk_evaluation_gmvp_independent_audit=gmvp,
                    flagged_month_audit=flags,
                    mac_vs_historical=comparison,
                    paper_note='Mac results are a distinct numerical realization. Update main tables and flagged-month narrative, not just the Limitation. These are retrospective/exploratory outcomes.',
                    not_proven=['Exact Linux paper numeric identity','EXPLAIN interpretability','REPORT manuscript rebuilding','New independent holdout'])
        evidence.parent.mkdir(parents=True,exist_ok=True)
        write_json(report,data)
        with zipfile.ZipFile(evidence,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            z.write(report,arcname='BC_RISK_Mac_Report.json')
            z.write(log,arcname='BC_RISK_Mac.log')
            for fname in EVIDENCE_FILES:
                path=out/fname
                require(path.is_file(),'Required evidence output missing: '+fname)
                z.write(path,arcname='RISK_Summaries/'+fname)
        data['evidence_zip_path']=str(evidence)
        data['evidence_zip_sha256']=sha(evidence)
        write_json(report,data)
        print('RISK MAC SCIENTIFIC SCORING + AUDIT: PASS. Evidence:',evidence,flush=True)
    except Exception as exc:
        data.update(status='FAIL_RISK_MAC',error=f'{type(exc).__name__}: {exc}',
                    traceback=traceback.format_exc(limit=6))
        write_json(report,data)
        print('RISK MAC REVISE:',exc,'\nSee report:',report,'\nLog:',log,flush=True)
        raise SystemExit(1)


if __name__=='__main__':
    main()
