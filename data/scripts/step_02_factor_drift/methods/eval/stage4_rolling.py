"""Post-hoc exploratory annual rolling revalidation of k for plain PCA only.

CAUTION: Stage 3 outcomes were viewed before this analysis. The 2018+ period is
no longer an untouched confirmatory holdout for this added design.
"""
from __future__ import annotations
import pandas as pd
from src.eval.walk_forward import EvalConfig, evaluate_months, tune_shared_k


def rolling_k_exploration(returns: pd.DataFrame, *, years: range=range(2018,2026)) -> tuple[pd.DataFrame,pd.DataFrame]:
    rows=[]; scores=[]
    for year in years:
        cfg=EvalConfig(validation_start=f"{year-3}-01-01",validation_end=f"{year-1}-12-31",
                       test_start=f"{year}-01-01",test_end=f"{year}-12-31")
        # select k using rolling prior 3 calendar years, never the year evaluated
        chosen, val=tune_shared_k(returns.loc[:cfg.validation_end],cfg)
        val.insert(0,"test_year",year)
        val["validation_window"]=f"{year-3}..{year-1}"
        scores.append(val)
        trial=evaluate_months(returns.loc[:cfg.test_end],start=cfg.test_start,end=cfg.test_end,
                              k=chosen,config=cfg,methods=("PCA-250","PCA-1500"))
        trial["chosen_k_past_only"]=int(chosen)
        trial["validation_window"]=f"{year-3}..{year-1}"
        rows.append(trial)
    return pd.concat(rows,ignore_index=True),pd.concat(scores,ignore_index=True)
