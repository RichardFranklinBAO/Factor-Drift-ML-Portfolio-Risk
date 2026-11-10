"""Step 01 — Read-only FF25 data profiling (NO cleaning of extreme returns).

INPUT: official archived 25-portfolio daily value-weighted FF25 ZIP.
OUTPUT: human-readable quality summary CSVs and a JSON evidence record.

The original file's PERCENT returns are converted to DECIMALS by the frozen
parser. This audit measures missingness, observed volatility, quantiles and
extreme events. It never imputes, winsorizes, z-scores, or alters model input.
Only observations through 2025-12-31 are evaluated.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load_french import parse_official_zip


PERIODS = (
    ("development", "2000-01-01", "2011-12-31"),
    ("validation", "2012-01-01", "2017-12-31"),
    ("retrospective_evaluation", "2018-01-01", "2025-12-31"),
)


def describe_one_series(series: pd.Series) -> dict:
    """Descriptive statistics for decimal daily returns; never modify series."""
    values = pd.to_numeric(series, errors="coerce")
    finite = values[np.isfinite(values)]
    q = finite.quantile([.01, .05, .5, .95, .99]) if len(finite) else None
    n = len(finite)
    return {
        "n_dates": int(len(values)),
        "n_valid_returns": int(n),
        "n_missing_or_nonfinite": int(len(values) - n),
        "missing_fraction": float(1 - n/len(values)) if len(values) else None,
        "mean_daily_return": float(finite.mean()) if n else None,
        "standard_deviation_daily_return": float(finite.std(ddof=1)) if n > 1 else None,
        "annualized_daily_std_sqrt252": float(finite.std(ddof=1)*np.sqrt(252)) if n > 1 else None,
        "min_daily_return": float(finite.min()) if n else None,
        "p01": float(q.loc[.01]) if n else None,
        "p05": float(q.loc[.05]) if n else None,
        "median": float(q.loc[.5]) if n else None,
        "p95": float(q.loc[.95]) if n else None,
        "p99": float(q.loc[.99]) if n else None,
        "max_daily_return": float(finite.max()) if n else None,
        "count_abs_return_gt_10pct": int((finite.abs() > .10).sum()),
        "count_abs_return_gt_20pct": int((finite.abs() > .20).sum()),
    }


def profile_returns(returns: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Summarize official parsed returns; uses no information after 2025."""
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise ValueError("Expected DatetimeIndex for official daily FF25 returns")
    if returns.index.has_duplicates or not returns.index.is_monotonic_increasing:
        raise ValueError("Dates must be unique and strictly ordered")
    if returns.shape[1] != 25 or returns.columns.has_duplicates:
        raise ValueError("Expected exactly 25 uniquely named portfolios")
    historical = returns.loc[returns.index <= pd.Timestamp("2025-12-31")]
    if historical.empty or historical.index.max().year != 2025:
        raise ValueError("Historical data must reach calendar year 2025")

    all_rows = []
    for portfolio in historical.columns:
        all_rows.append({"portfolio": portfolio, "period": "all_available_to_2025",
                         **describe_one_series(historical[portfolio])})
        for period, start, end in PERIODS:
            sample = historical.loc[start:end, portfolio]
            if sample.empty:
                raise ValueError(f"Expected observations for {period}: {portfolio}")
            all_rows.append({"portfolio": portfolio, "period": period,
                             **describe_one_series(sample)})

    portfolio_table = pd.DataFrame(all_rows)
    period_rows = []
    for period, start, end in PERIODS:
        sample = historical.loc[start:end]
        finite = np.isfinite(sample.to_numpy(dtype=float))
        period_rows.append({
            "period": period, "first_date": str(sample.index.min().date()),
            "last_date": str(sample.index.max().date()),
            "n_trading_dates": int(len(sample)),
            "n_portfolios": int(sample.shape[1]),
            "n_valid_portfolio_day_returns": int(finite.sum()),
            "n_missing_or_nonfinite_portfolio_day_returns": int((~finite).sum()),
            "n_extreme_abs_return_gt_10pct": int(((np.abs(sample.to_numpy(dtype=float)) > .10) & finite).sum()),
            "n_extreme_abs_return_gt_20pct": int(((np.abs(sample.to_numpy(dtype=float)) > .20) & finite).sum()),
        })
    period_table = pd.DataFrame(period_rows)
    all_values = historical.to_numpy(dtype=float)
    report = {
        "status": "PASS_READ_ONLY_DATA_PROFILE",
        "data_units": "decimal daily simple returns, converted from official percentages",
        "source_table": "Official value-weighted FF25 daily block only",
        "n_portfolios": 25,
        "first_available_date": str(historical.index.min().date()),
        "last_included_date": str(historical.index.max().date()),
        "historical_trading_days": int(len(historical)),
        "n_nonfinite_portfolio_day_values": int((~np.isfinite(all_values)).sum()),
        "n_observations_after_2025_included": 0,
        "return_changes": {
            "percentage_to_decimal_in_original_parser": True,
            "missing_value_imputation": False,
            "winsorization": False,
            "outlier_deletion": False,
            "global_z_score_standardization": False,
        },
        "note": "StandardScaler is used inside the LINEAR training pipeline, not here; "
                "raw return standard deviations are descriptive risk statistics, not preprocessing.",
        "periods": list(period_table.period),
    }
    return report, portfolio_table, period_table


def write_profile(source: Path, output_dir: Path) -> dict:
    """Parse the frozen ZIP and write only small aggregate QA outputs."""
    returns, metadata = parse_official_zip(source)
    report, by_portfolio, by_period = profile_returns(returns)
    report["source_zip_sha256"] = metadata["zip_sha256"]
    output_dir.mkdir(parents=True, exist_ok=True)
    by_portfolio.to_csv(output_dir/"step01_data_quality_by_portfolio.csv", index=False,
                        float_format="%.17g")
    by_period.to_csv(output_dir/"step01_data_quality_by_period.csv", index=False)
    (output_dir/"step01_data_profile.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Private report directory")
    args = parser.parse_args()
    result = write_profile(args.source.expanduser().resolve(), args.out.expanduser().resolve())
    print(f"Step 01 descriptive QA PASS: 25 portfolios, {result['historical_trading_days']} days")


if __name__ == "__main__":
    main()
