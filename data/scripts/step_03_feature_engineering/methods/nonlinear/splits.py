"""Immutable calendar-month split masks; no row-wise random splitting."""
from __future__ import annotations
import pandas as pd


def split_for_target_month(period: pd.Period | str) -> str:
    p = pd.Period(period, freq="M")
    if pd.Period("2000-01", "M") <= p <= pd.Period("2011-12", "M"):
        return "development"
    if pd.Period("2012-01", "M") <= p <= pd.Period("2017-12", "M"):
        return "validation"
    if pd.Period("2018-01", "M") <= p <= pd.Period("2025-12", "M"):
        return "historical_exploratory"
    raise ValueError("FEATURE target outside authorized 2000-2025 range, including quarantined 2026")


def assert_month_grouped(panel: pd.DataFrame) -> None:
    splits = panel.groupby("target_month")["sample_split"].nunique()
    if not splits.eq(1).all():
        raise AssertionError("Cross-sectional portfolio rows split across calendar groups")
    counts = panel.groupby("target_month")["portfolio_id"].nunique()
    if not counts.eq(25).all():
        raise AssertionError("Exactly 25 unique portfolios required per calendar month")
