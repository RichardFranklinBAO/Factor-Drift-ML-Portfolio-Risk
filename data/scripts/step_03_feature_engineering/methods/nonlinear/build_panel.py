"""FEATURE reproducible frozen-official-FF25 -> historical monthly risk ML panel.

IMPORTANT: FEATURE builds only observations/features/labels. It does NOT fit any
estimators or inspect/release quarantined 2026 outcomes. The frozen original
archive can contain 2026 returns, but it is cut at 2025-12-31 before any
analytics, label generation, or future-split processing.

Usage: python -m src.nonlinear.build_panel --zip /path/to/25_Portfolios_5x5_Daily_CSV.zip
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load_french import parse_official_zip, OFFICIAL_URL
from src.nonlinear.features import A_FEATURE_COLUMNS, B_FEATURE_COLUMNS, past_only_features
from src.nonlinear.labels import next_month_second_moment
from src.nonlinear.splits import assert_month_grouped, split_for_target_month

FROZEN_DATA_SHA256 = "820936bd308756c3f66afbb211c9a2a929fed5f8fcf6253fc8a1dfbe2f7c7276"
WINDOW_START = "1994-01-01"
DATA_CUTOFF = "2025-12-31"
EARLIEST_TARGET = "2000-01"
LATEST_TARGET = "2025-12"
ASSUMPTION = "after last observed target-month close; actual official data release/vintage unknown"
EXPECTED_FF25_COLUMNS = (
    "SMALL LoBM", "ME1 BM2", "ME1 BM3", "ME1 BM4", "SMALL HiBM",
    "ME2 BM1", "ME2 BM2", "ME2 BM3", "ME2 BM4", "ME2 BM5",
    "ME3 BM1", "ME3 BM2", "ME3 BM3", "ME3 BM4", "ME3 BM5",
    "ME4 BM1", "ME4 BM2", "ME4 BM3", "ME4 BM4", "ME4 BM5",
    "BIG LoBM", "ME5 BM2", "ME5 BM3", "ME5 BM4", "BIG HiBM",
)


def make_panel(archive_decimal_returns: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build 7,800 portfolio-month target rows from history only.

    Does not inspect values for years >= 2026. Return dataframe is first sliced
    to approved years. Strictly validate window and ordering before computation.
    """
    # 2026 quarantine FIRST; before any values or returns summaries are accessed.
    returns = archive_decimal_returns.loc[WINDOW_START:DATA_CUTOFF].copy()
    if tuple(map(str, returns.columns)) != EXPECTED_FF25_COLUMNS:
        raise ValueError("Official FF25 column identities/order mismatch; ordinal style codes would be invalid")
    if returns.shape[1] != 25 or len(returns) == 0 or not returns.index.is_unique:
        raise ValueError("FF25 unique dates and exactly 25 portfolios required")
    if not returns.index.is_monotonic_increasing:
        raise ValueError("Unsorted daily source index")
    if not returns.columns.is_unique or returns.isna().to_numpy().any() or not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Missing, duplicate or nonfinite FF25 data cannot be imputed")
    if (returns.to_numpy() < -1).any() or (returns.to_numpy() > 1).any():
        raise ValueError("Unreasonable decimal simple return magnitude")
    if returns.loc["1994-01-01":"1999-12-31"].shape[0] < 1500:
        raise ValueError("Missing feature-only 1994-1999 warm-up")
    if returns.index.max() < pd.Timestamp(DATA_CUTOFF) or returns.index.min().year != 1994:
        raise ValueError("Source does not fully cover approved warm-up/target period")

    # The source archive contains (in this release) dates after 2025-12, but
    # those are NEVER accessed from this trimmed `returns` object.
    dates = returns.index
    vals = returns.to_numpy(dtype=np.float64)
    rows = []
    splits = []
    columns = list(map(str, returns.columns))
    for period in pd.period_range(EARLIEST_TARGET, LATEST_TARGET, freq="M"):
        start = pd.Timestamp(period.start_time)
        stop = pd.Timestamp(period.end_time)
        lo = int(dates.searchsorted(start, side="left"))
        hi = int(dates.searchsorted(stop, side="right"))
        if lo == hi or lo < 1500:
            raise ValueError(f"Target month {period} lacks valid history or daily observations")
        prev_period = period - 1
        prev_mask = dates[:lo].to_period("M") == prev_period
        prev = vals[:lo][prev_mask]
        if prev.shape[0] < 1:
            raise ValueError(f"No previous complete monthly observations: {period}")
        past = vals[:lo]
        target = vals[lo:hi]
        decision = dates[lo - 1]
        first_target, last_target = dates[lo], dates[hi - 1]
        if decision.to_period("M") != prev_period or first_target.to_period("M") != period:
            raise AssertionError("Improper month-end decision or target index")
        a, b = past_only_features(past, prev)
        y = next_month_second_moment(target)
        phase = split_for_target_month(period)
        date_string = decision.date().isoformat()
        split_record = {
            "target_month": str(period), "sample_split": phase,
            "decision_date": date_string,
            "target_first_day": first_target.date().isoformat(),
            "target_last_day": last_target.date().isoformat(),
            "label_available_at": last_target.date().isoformat(),
            "label_vintage_assumption": ASSUMPTION,
            "n_target_trading_days": int(hi - lo),
            "n_available_previous_trading_days": int(lo),
            "n_portfolio_rows": 25,
        }
        splits.append(split_record)
        for i, name in enumerate(columns):
            row = {
                "portfolio_id": name,
                "portfolio_order": i,
                "target_month": str(period),
                "sample_split": phase,
                "decision_date": date_string,
                "feature_asof": date_string,
                "max_feature_raw_date": date_string,
                "target_first_day": first_target.date().isoformat(),
                "target_last_day": last_target.date().isoformat(),
                "label_available_at": last_target.date().isoformat(),
                "label_vintage_assumption": ASSUMPTION,
                "n_target_trading_days": int(hi - lo),
                "n_available_previous_trading_days": int(lo),
                "featureset": "A+B_available",
            }
            row.update({k: float(v[i]) for k, v in a.items()})
            row.update(b)
            row["target_variance"] = float(y[i])
            rows.append(row)
    panel = pd.DataFrame(rows)
    split_meta = pd.DataFrame(splits)
    assert_month_grouped(panel)
    assert len(panel) == 7800 and len(split_meta) == 312, "Unexpected authorized sample count"
    if (panel["target_month"] >= "2026-01").any() or (panel["decision_date"] >= "2026-01-01").any():
        raise AssertionError("2026 quarantine broken")
    if not (pd.to_datetime(panel.max_feature_raw_date) < pd.to_datetime(panel.target_first_day)).all():
        raise AssertionError("Future feature lookahead detected")
    if not (pd.to_datetime(panel.label_available_at) >= pd.to_datetime(panel.target_last_day)).all():
        raise AssertionError("Label availability violates calendar time")
    if not np.isfinite(panel.loc[:, list(B_FEATURE_COLUMNS)+["target_variance"]].to_numpy(dtype=float)).all():
        raise AssertionError("Feature/target NaN or inf")
    if not (panel.target_variance > 0).all():
        raise AssertionError("Non-positive target")
    return panel, split_meta


def make_ab_views(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    identity = [
        "portfolio_id", "portfolio_order", "target_month", "sample_split",
        "decision_date", "feature_asof", "max_feature_raw_date",
        "target_first_day", "target_last_day", "label_available_at",
        "label_vintage_assumption", "n_target_trading_days", "featureset", "target_variance",
    ]
    a = panel.loc[:, identity + list(A_FEATURE_COLUMNS)].copy()
    b = panel.loc[:, identity + list(B_FEATURE_COLUMNS)].copy()
    a["featureset"] = "A"
    b["featureset"] = "B"
    if not a["target_variance"].equals(b["target_variance"]):
        raise AssertionError("A/B view label mismatch")
    assert a["portfolio_id"].equals(b["portfolio_id"])
    assert a["target_month"].equals(b["target_month"])
    return a, b


def audit_against_frozen_diagnostics(panel: pd.DataFrame, historical_diagnostics_path: Path) -> dict:
    """Past window comparison with the exact original Stage-2 diagnostic outputs."""
    original = pd.read_csv(historical_diagnostics_path)
    x = panel.loc[panel.portfolio_order.eq(0),
                  ["target_month", "pca_projector_distance", "pca_short_eigengap_ratio"]]
    merged = original.merge(x, left_on="period", right_on="target_month", how="inner", validate="one_to_one")
    if len(merged) < 200:
        raise AssertionError("Too few matching original PCA diagnostic months")
    dst = np.abs(merged.projector_distance - merged.pca_projector_distance)
    gap = np.abs(merged.short_eigengap_ratio - merged.pca_short_eigengap_ratio)
    dmax, gmax = float(dst.max()), float(gap.max())
    if dmax > 1e-9 or gmax > 1e-11:
        raise AssertionError(f"Frozen PCA mismatch: D {dmax}, gap {gmax}")
    return {
        "overlapping_months": len(merged),
        "first": str(merged.period.iloc[0]), "last": str(merged.period.iloc[-1]),
        "max_abs_projector_distance_diff": dmax,
        "max_abs_short_eigengap_ratio_diff": gmax,
        "comparison_tolerance_distance": 1e-9,
        "comparison_tolerance_gap": 1e-11,
        "comparison_source": str(historical_diagnostics_path),
    }


def write_output(panel: pd.DataFrame, splits: pd.DataFrame, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    a, b = make_ab_views(panel)
    out = {
        "FEATURE_ML_PANEL.csv": panel,
        "FEATURE_FEATURES_A.csv": a,
        "FEATURE_FEATURES_B.csv": b,
        "FEATURE_SPLIT_METADATA.csv": splits,
    }
    hashes = {}
    for filename, frame in out.items():
        dest = output_dir / filename
        frame.to_csv(dest, index=False, float_format="%.17g")
        hashes[filename] = hashlib.sha256(dest.read_bytes()).hexdigest()
    return hashes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs/nonlinear/tables"))
    parser.add_argument("--qa", type=Path, default=Path("outputs/nonlinear/audit/FEATURE_PANEL_QA.json"))
    parser.add_argument("--frozen-diagnostics", type=Path, default=Path("outputs/tables/factor_drift_monthly.csv"))
    args = parser.parse_args()
    actual_hash = hashlib.sha256(args.zip.read_bytes()).hexdigest()
    if actual_hash != FROZEN_DATA_SHA256:
        raise ValueError(f"Official ZIP hash mismatch {actual_hash}")
    # This existing loader reads archive bytes in memory, but no 2026 outcome is
    # inspected/used. Slice in make_panel before accessing return values.
    source, meta = parse_official_zip(args.zip)
    panel, split_meta = make_panel(source)
    comparison = audit_against_frozen_diagnostics(panel, args.frozen_diagnostics)
    output_hashes = write_output(panel, split_meta, args.out)
    qa = {
        "status": "PASS", "official_source_url": OFFICIAL_URL,
        "official_zip_sha256": actual_hash,
        "source_parser": "src.data.load_french.parse_official_zip",
        "return_units": "decimal simple daily returns; target unit squared decimal daily returns",
        "target_definition": "mean of the next complete calendar month daily return squares",
        "label_availability_convention": ASSUMPTION,
        "source_publication_vintage_verified": False,
        "label_floor_used": False, "future_prediction_floor_approved_for_LINEAR": 1e-10,
        "earliest_supervised_target": str(panel.target_month.min()),
        "last_supervised_target": str(panel.target_month.max()),
        "n_months": int(panel.target_month.nunique()),
        "n_portfolio_months": len(panel), "n_portfolios": int(panel.portfolio_id.nunique()),
        "warmup_1994_1999_as_features_only": True,
        "no_2026_outcomes_generated": bool((panel.target_month < "2026-01").all()),
        "A_predictors": list(A_FEATURE_COLUMNS),
        "B_predictors": list(B_FEATURE_COLUMNS),
        "by_split": {split: {"months": int(g.target_month.nunique()), "rows": len(g)} for split,g in panel.groupby("sample_split")},
        "frozen_PCA_comparison": comparison,
        "target_min": float(panel.target_variance.min()),
        "target_median": float(panel.target_variance.median()),
        "target_max": float(panel.target_variance.max()),
        "distance_min": float(panel.pca_projector_distance.min()),
        "distance_max": float(panel.pca_projector_distance.max()),
        "eigengap_min": float(panel.pca_short_eigengap_ratio.min()),
        "eigengap_max": float(panel.pca_short_eigengap_ratio.max()),
        "file_sha256": output_hashes,
    }
    args.qa.parent.mkdir(parents=True, exist_ok=True)
    args.qa.write_text(json.dumps(qa, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k:v for k,v in qa.items() if k not in ("A_predictors","B_predictors")}, indent=2))


if __name__ == "__main__":
    main()
