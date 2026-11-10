"""Fixed equal-weight one-day squared-return variance forecast scoring.

A common *fixed* portfolio avoids conflating forecast quality with the
model-specific GMVP allocations. All predicted variances were made at the prior
month-end; squared daily equal-weight returns are then scored ex post.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def evaluate_ew_one_day(returns: pd.DataFrame, month_predictions: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame]:
    methods=set(month_predictions.method)
    if month_predictions.duplicated(["period","method"]).any() or not methods:
        raise ValueError("invalid duplicate or empty forecasts")
    grouped = returns.loc["2018-01-01":"2025-12-31"].groupby(
        returns.loc["2018-01-01":"2025-12-31"].index.to_period("M"),sort=True)
    month_returns={str(p):block.to_numpy().mean(axis=1) for p,block in grouped}
    daily_rows=[]; summaries=[]
    for record in month_predictions.itertuples(index=False):
        realized=month_returns[record.period]
        assert len(realized)==int(record.n_days)
        forecast=float(record.predict_variance_sum/record.n_days)
        if not np.isfinite(forecast) or forecast<=0:raise RuntimeError("invalid predicted variance")
        squared=realized**2
        # Gaussian variance-score / QLIKE, log(sigma2)+r2/sigma2,
        # consistent with zero-mean daily returns assumed in Stage 3.
        scores=np.log(forecast)+squared/forecast
        errors=(squared-forecast)**2
        daily_rows.append({"period":record.period,"method":record.method,"n_days":len(realized),
                           "sum_ew_daily_qlike":float(scores.sum()),
                           "sum_squared_return_prediction_error":float(errors.sum()),
                           "sum_ew_realized_squared":float(squared.sum()),
                           "sum_ew_predicted_variance":float(len(realized)*forecast)})
    monthly=pd.DataFrame(daily_rows)
    for method,g in monthly.groupby("method"):
        n=g.n_days.sum()
        summaries.append({"method":method,"n_days":int(n),"n_months":len(g),
                          "daily_ew_qlike":float(g.sum_ew_daily_qlike.sum()/n),
                          "daily_ew_variance_mse":float(g.sum_squared_return_prediction_error.sum()/n),
                          "ew_std_ratio":float(np.sqrt(g.sum_ew_realized_squared.sum()/g.sum_ew_predicted_variance.sum()))})
    return monthly,pd.DataFrame(summaries)
