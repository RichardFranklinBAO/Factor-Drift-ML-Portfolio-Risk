"""Daily risk evaluation of monthly-ahead forecasts; as-of trading date enforced."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from src.models.cov_baselines import sample_cov, ledoit_wolf_cov
from src.models.pca import pca_factor_cov

METHODS = ("Sample-250", "LedoitWolf-250", "PCA-250", "PCA-1500")


@dataclass(frozen=True)
class EvalConfig:
    short_window: int = 250
    long_window: int = 1500
    candidate_k: tuple[int, ...] = (2, 3, 5, 8)
    validation_start: str = "2012-01-01"
    validation_end: str = "2017-12-31"
    test_start: str = "2018-01-01"
    test_end: str = "2025-12-31"


def covariance_at(returns: pd.DataFrame, as_of: pd.Timestamp, *, k: int, config: EvalConfig) -> dict[str, np.ndarray]:
    """Prediction at as_of must be unchanged by any return rows > as_of."""
    past = returns.loc[:pd.Timestamp(as_of)]
    if past.empty or past.index[-1] != pd.Timestamp(as_of):
        raise ValueError("as_of must coincide with an observed trading date")
    if len(past) < config.long_window:
        raise ValueError("Insufficient history for long-window PCA")
    short = past.iloc[-config.short_window:].to_numpy()
    long = past.iloc[-config.long_window:].to_numpy()
    return {
        "Sample-250": sample_cov(short),
        "LedoitWolf-250": ledoit_wolf_cov(short),
        "PCA-250": pca_factor_cov(short, k),
        "PCA-1500": pca_factor_cov(long, k),
    }


def score_forecast(sigma: np.ndarray, future_returns: np.ndarray) -> dict[str, float]:
    """Raw Gaussian covariance loss: log|S| + r' S^-1 r (daily decimals).

    Uncentered r is deliberate: zero conditional mean assumed, held fixed
    across methods. Equal-weight returns squared calibrate daily risk forecasts.
    """
    L = np.linalg.cholesky(sigma)
    logdet = float(2 * np.log(np.diag(L)).sum())
    whitened = solve_triangular(L, future_returns.T, lower=True, check_finite=True)
    quadratic = np.sum(whitened ** 2, axis=0)
    n = future_returns.shape[0]
    w = np.full(sigma.shape[0], 1.0 / sigma.shape[0])
    predicted_var = float(w @ sigma @ w)
    realized_sq = np.square(future_returns @ w)
    return {
        "n_days": int(n),
        "loss_sum": float(n * logdet + quadratic.sum()),
        "predict_variance_sum": float(n * predicted_var),
        "realized_squared_sum": float(realized_sq.sum()),
    }


def evaluate_months(
    returns: pd.DataFrame, *, start: str, end: str, k: int, config: EvalConfig,
    methods: tuple[str, ...] = METHODS,
) -> pd.DataFrame:
    """Month m's Sigma is formed at LAST observed trading date of month m-1.

    2018-01 is necessarily forecast at 2017-12's final observed day. Data
    in month m are read only *after* the already-frozen Sigma is estimated.
    """
    returns = returns.sort_index()
    if not returns.index.is_unique or returns.isna().any().any():
        raise ValueError("Invalid panel; run data audit first")
    if not pd.DatetimeIndex(returns.index).is_monotonic_increasing:
        raise ValueError("Nonmonotonic trading dates")
    records = []
    month_start = pd.Timestamp(start)
    month_end = pd.Timestamp(end)
    eligible = returns.loc[start:end]
    for period, block in eligible.groupby(eligible.index.to_period("M"), sort=True):
        # Guard against a partial month when a user runs a non-month-boundary range.
        first = block.index[0]
        history = returns.loc[returns.index < first]
        if len(history) < config.long_window:
            raise ValueError(f"Need {config.long_window} history rows before {period}")
        as_of = history.index[-1]
        assert as_of < first
        forecasts = covariance_at(returns, as_of, k=k, config=config)
        future = block.to_numpy()
        for method in methods:
            values = score_forecast(forecasts[method], future)
            records.append({"period": str(period), "year": period.year,
                            "as_of": str(as_of.date()), "first_oos": str(first.date()),
                            "last_oos": str(block.index[-1].date()),
                            "method": method, "k": int(k) if "PCA" in method else None,
                            **values})
    return pd.DataFrame.from_records(records)


def tune_shared_k(returns: pd.DataFrame, config: EvalConfig) -> tuple[int, pd.DataFrame]:
    """Select ONE common k across PCA horizons from validation ONLY, minimizing
    mean daily Gaussian covariance loss pooled across short and long PCA.
    The 2018+ test period does not influence selection.
    """
    results = []
    for k in config.candidate_k:
        validation = evaluate_months(
            returns.loc[:config.validation_end], start=config.validation_start,
            end=config.validation_end, k=k, config=config,
            methods=("PCA-250", "PCA-1500"),
        )
        for method, grp in validation.groupby("method"):
            results.append({"k": k, "method": method,
                            "mean_gaussian_loss": grp.loss_sum.sum() / grp.n_days.sum(),
                            "n_days": int(grp.n_days.sum())})
    tuning = pd.DataFrame(results)
    score = tuning.groupby("k").mean_gaussian_loss.mean().sort_values(kind="stable")
    # Reproducible tie break: smallest k.
    best = min(score.index, key=lambda k: (score.loc[k], k))
    return int(best), tuning


def summarize_oos(months: pd.DataFrame, config: EvalConfig) -> pd.DataFrame:
    scopes: list[tuple[str, pd.DataFrame]] = [
        ("full_2018_2025", months),
        ("2018_2020", months[months.year.between(2018, 2020)]),
        ("2022_2023", months[months.year.between(2022, 2023)]),
    ]
    scopes += [(str(year), months[months.year == year]) for year in range(2018, 2026)]
    rows = []
    for scope, part in scopes:
        for method in METHODS:
            sub = part.loc[part.method == method]
            if sub.empty:
                raise ValueError(f"No OOS evaluation for {scope} and {method}")
            n_days = int(sub.n_days.sum())
            pred = float(sub.predict_variance_sum.sum())
            real = float(sub.realized_squared_sum.sum())
            ratio = float(np.sqrt(real / pred))
            rows.append({"method": method, "scope": scope,
                         "period_first": sub.first_oos.min(), "period_last": sub.last_oos.max(),
                         "n_months": int(len(sub)), "n_days": n_days,
                         "k": int(sub.k.dropna().iloc[0]) if "PCA" in method else "",
                         "oos_gaussian_cov_loss": float(sub.loss_sum.sum() / n_days),
                         "ew_vol_calibration_realized_over_predicted": ratio,
                         "ew_absolute_calibration_error": abs(ratio - 1.0),
                         "predicted_ew_daily_vol": float(np.sqrt(pred / n_days)),
                         "realized_ew_daily_vol": float(np.sqrt(real / n_days))})
    result = pd.DataFrame(rows)
    # Same outcome has different forecasts. A relative loss helps comparison
    # but is defined within the SAME calendar scope only.
    reference = result[result.method == "Sample-250"].set_index("scope").oos_gaussian_cov_loss
    result["loss_minus_sample250"] = result.apply(
        lambda r: r.oos_gaussian_cov_loss - reference.loc[r.scope], axis=1)
    return result
