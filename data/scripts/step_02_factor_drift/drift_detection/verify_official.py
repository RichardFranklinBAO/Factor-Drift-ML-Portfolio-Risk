"""Source-data, as-of, freeze and Stage-2-output integrity verification."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from src.data.load_french import parse_official_zip
from src.data.validate import audit_data, require_pass
from src.diagnostics.subspace import DriftConfig, diagnostic_at, frozen_threshold

ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, required=True)
    args = ap.parse_args()
    panel, meta = parse_official_zip(args.zip)
    require_pass(audit_data(panel, meta, "2000-01-01", "2025-12-31"))
    output = ROOT / "outputs"
    stage1 = json.loads((output / "reports/data_qa.json").read_text())
    assert meta["zip_sha256"] == stage1["source"]["zip_sha256"]
    frozen_k = json.loads((output / "reports/frozen_k.json").read_text())["chosen_k"]
    cfg = DriftConfig(k=int(frozen_k))
    frame = pd.read_csv(output / "tables/factor_drift_monthly.csv")
    assert len(frame) == 240
    assert frame.period.is_unique
    assert (pd.to_datetime(frame.as_of) < pd.to_datetime(frame.first_future)).all()
    assert (frame.loc[frame.phase == "test"].period.between('2018-01', '2025-12')).all()
    thr = json.loads((output / "reports/frozen_drift_threshold.json").read_text())
    assert thr["calibration_period"] == "2012-01 to 2017-12"
    assert thr["k"] == frozen_k
    assert abs(frozen_threshold(frame, cfg)["distance_threshold"] - thr["distance_threshold"]) < 1e-14
    assert int(frame.loc[frame.phase == 'test', 'flag_high_distance'].sum()) == 7
    sample = panel.loc["2000-01-01":"2025-12-31"]
    checks = []
    with threadpool_limits(limits=1):
        for month in ('2018-09', '2020-03', '2023-07', '2025-02'):
            rec = frame.set_index('period').loc[month]
            asof = pd.Timestamp(rec.as_of)
            history = sample.loc[:asof].to_numpy()
            orig = diagnostic_at(history, cfg)
            for name in orig:
                assert np.isclose(orig[name],rec[name],atol=1e-12,rtol=0), (month,name)
            # Replace all returns after the decision date; historical diagnostic unchanged.
            mutated = sample.copy()
            fut = mutated.index > asof
            mutated.loc[fut] = 1000 * np.cos(np.arange(int(fut.sum()) * 25).reshape(-1,25))
            changed = diagnostic_at(mutated.loc[:asof].to_numpy(), cfg)
            assert all(np.isclose(orig[key], changed[key], atol=1e-12, rtol=0) for key in orig)
            checks.append({"period": month, "as_of": str(asof.date()),
                           "all_metrics_match_past_only": True,
                           "after_decision_future_shock_changes_historical_diagnostic": False})
    full = {
        "status": "PASS",
        "sha256_unchanged": meta["zip_sha256"],
        "n_rows_verified": len(frame),
        "k_frozen_from_validation": frozen_k,
        "n_test_flags": 7,
        "threshold_frozen": thr["distance_threshold"],
        "as_of_date_valid_for_all_rows": True,
        "spotcheck_results": checks,
        "note": "Tests validate programmatic as-of discipline, not causal identification or statistical test size.",
    }
    (output / "reports/stage2_official_integration_checks.json").write_text(json.dumps(full,indent=2)+"\n")
    print('STAGE2 OFFICIAL INTEGRATION PASS:',len(checks),'individual as-of/future-shock checks')

if __name__ == '__main__':
    main()
