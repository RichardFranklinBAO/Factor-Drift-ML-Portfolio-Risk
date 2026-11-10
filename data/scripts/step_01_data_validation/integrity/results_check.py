"""Numerical regression against the original paper's 14 model rows.

verify_existing: validates committed historical tables, NOT a fresh reconstruction.
The separate reference-only verifier can require fresh output timestamps.
Python standard library only; intentionally independent of model training dependencies.
"""
from __future__ import annotations
import csv, json, math, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'public_release/scientific_reference_results.json'
LOSS = 'outputs/nonlinear/risk_evaluation/RISK_25D_MODEL_COMPARISON.csv'
MASTER = 'outputs/nonlinear/risk_evaluation/RISK_THREE_LEVEL_MASTER_COMPARISON.csv'
FLAGS = 'outputs/nonlinear/risk_evaluation/RISK_FLAGGED_MONTH_SUMMARY.json'


def _rows(path: Path):
    with path.open(newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    assert rows and all('model' in x for x in rows), f'Bad model CSV: {path}'
    output = {r['model']:r for r in rows}
    assert len(output)==len(rows), f'Duplicate model names in {path}'
    return output


def verify(root: Path = ROOT, *, require_fresh_after_ns: int | None = None):
    root = Path(root)
    ref = json.loads((root/'public_release/scientific_reference_results.json').read_text())
    paths = [root/LOSS, root/MASTER, root/FLAGS]
    for p in paths:
        if not p.is_file(): raise AssertionError(f'Missing original-result output: {p}')
        if require_fresh_after_ns is not None and p.stat().st_mtime_ns < require_fresh_after_ns:
            raise AssertionError(f'STALE OUTPUT: {p}; cannot claim a fresh reproduction')
    loss,master = _rows(paths[0]), _rows(paths[1])
    expected = ref['models']
    if set(loss)!=set(expected) or set(master)!=set(expected):
        raise AssertionError(f'14-model inventory differs. expected={sorted(expected)}, loss={sorted(loss)}, master={sorted(master)}')
    max_err = {'mean_daily_gaussian_loss':0.0,'gmvp_realized_ann_vol_gross_pct':0.0}
    floors = {}
    for model, values in expected.items():
        # Reference-only numerical control, not the Mac-native manuscript.
        model_loss = float(loss[model]['mean_daily_gaussian_loss'])
        master_loss = float(master[model]['full_25d_mean_daily_gaussian_loss'])
        master_vol = float(master[model]['gmvp_realized_ann_vol_gross_pct'])
        for value,name,target,tol in [
             (model_loss,'mean_daily_gaussian_loss',values['mean_daily_gaussian_loss'],5e-4),
             (master_loss,'master full_25d_mean_daily_gaussian_loss',values['mean_daily_gaussian_loss'],5e-4),
             (master_vol,'gmvp_realized_ann_vol_gross_pct',values['gmvp_realized_ann_vol_gross_pct'],5e-5)]:
            if not math.isfinite(value) or abs(value-target)>tol:
                raise AssertionError(f'{model} {name}: expected={target:.12g}; got={value:.12g}; tolerance={tol}')
        for key,error in [('mean_daily_gaussian_loss',abs(model_loss-values['mean_daily_gaussian_loss'])),
                          ('gmvp_realized_ann_vol_gross_pct',abs(master_vol-values['gmvp_realized_ann_vol_gross_pct']))]:
            max_err[key]=max(max_err[key],error)
        n = int(master[model]['n_positive_prediction_floor_events'])
        if n!=values['n_positive_prediction_floor_events']:
            raise AssertionError(f'{model} negative variance floor count mismatch: {n}')
        if n: floors[model]=n
    if floors != {'XGB-A':4,'Ridge_FullA':3} or sum(floors.values())!=7:
        raise AssertionError(f'Seven original negative forecast events were lost: {floors}')
    flagged = json.loads(paths[2].read_text())
    if flagged['flagged_events']!=7 or set(flagged['months'])!={'2020-06','2023-04'}:
        raise AssertionError('Failure-month provenance mismatch')
    if loss['XGB-A']['mean_daily_gaussian_loss'] and float(loss['XGB-A']['mean_daily_gaussian_loss'])<100000:
        raise AssertionError('XGB-A catastrophic loss must be retained')
    if float(loss['Ridge_FullA']['mean_daily_gaussian_loss'])<100000:
        raise AssertionError('Ridge_FullA catastrophic loss must be retained')
    return {'status':'PASS', 'comparison':'FRESH REBUILD' if require_fresh_after_ns is not None else 'HISTORICAL COMMITTED CSV ONLY',
            'models_checked':len(expected), 'gaussian_loss_rows':len(loss), 'gmvp_volatility_rows':len(master),
            'negative_variance_floor_events':sum(floors.values()), 'floor_models':floors, 'max_abs_error':max_err,
            'note':'No independent reproduction is implied by verify-existing.' if require_fresh_after_ns is None else 'All three compared result files must have been written since this pipeline started.'}


def main():
    print(json.dumps(verify(), indent=2))


if __name__ == '__main__': main()
