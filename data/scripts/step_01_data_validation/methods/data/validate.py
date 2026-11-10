"""Hard-stop data QA. Never turn missing returns into zeros."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd


def audit_data(df: pd.DataFrame, meta: dict, start: str, end: str) -> dict:
    chosen = df.loc[start:end]
    duplicate_count = int(df.index.duplicated().sum())
    nonmonotonic = not df.index.is_monotonic_increasing
    invalid_nonfinite = int(np.isinf(df.to_numpy()).sum())
    n_missing_full = int(df.isna().to_numpy().sum())
    n_missing_main = int(chosen.isna().to_numpy().sum())
    unusual = int((chosen.abs() > 1.0).to_numpy().sum())
    problems = []
    if len(df.columns) != 25 or not df.columns.is_unique:
        problems.append("Expected 25 unique portfolio columns")
    if duplicate_count:
        problems.append("Duplicate dates")
    if nonmonotonic:
        problems.append("Date index not strictly ascending")
    if invalid_nonfinite:
        problems.append("Infinite returns")
    if n_missing_main:
        problems.append("NaN / missing sentinel within the fixed sample; review before model use")
    if unusual:
        problems.append("Daily magnitude > 100%; inspect potential source/unit issues")
    if chosen.empty or chosen.index.min().year != pd.Timestamp(start).year or chosen.index.max().year != pd.Timestamp(end).year:
        problems.append("Main sample does not cover both requested boundary years")
    if any(not pd.api.types.is_numeric_dtype(dtype) for dtype in chosen.dtypes):
        problems.append("Non-numeric returns")
    return {
        "status": "PASS" if not problems else "FAIL",
        "problems": problems,
        "source": meta,
        "full_rows": int(len(df)), "full_first": str(df.index.min().date()),
        "full_last": str(df.index.max().date()),
        "sample_start_requested": start, "sample_end_requested": end,
        "sample_first": str(chosen.index.min().date()) if not chosen.empty else None,
        "sample_last": str(chosen.index.max().date()) if not chosen.empty else None,
        "sample_rows": int(len(chosen)), "n_portfolios": int(len(df.columns)),
        "duplicate_dates": duplicate_count, "unsorted_dates": nonmonotonic,
        "nonfinite_inf": invalid_nonfinite,
        "missing_cells_full": n_missing_full, "missing_cells_sample": n_missing_main,
        "missing_by_column_sample": {k: int(v) for k, v in chosen.isna().sum().items() if v},
        "daily_magnitude_above_100pct": unusual,
        "year_counts": {str(k): int(v) for k, v in chosen.groupby(chosen.index.year).size().items()},
        "columns": list(map(str, df.columns)),
        "return_unit_after_conversion": "decimal",
        "official_US_2025_processing_change": "CRSP FIZ to CIZ starting Jan 2025 release; source vintages may differ",
    }


def save_audit(report: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def require_pass(report: dict) -> None:
    if report["status"] != "PASS":
        raise ValueError("Data QA FAIL: " + "; ".join(report["problems"]))
