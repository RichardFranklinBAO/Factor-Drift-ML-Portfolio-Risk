"""Stage-3 validation / holdout walk-forward with gated latent state.

PCA k=5 and one-sided gate=2012--2017 95th percentile are carried from Stages
1/2. SR regularization tuned by 2012--2017 only, no test refitting.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from src.eval.walk_forward import score_forecast, covariance_at, EvalConfig
from src.models.stage3 import Stage3Config, fixed_ff25_economic_prior, make_ewma_factor_forecasts

STAGE1_METHODS = ("Sample-250", "LedoitWolf-250", "PCA-250", "PCA-1500")
STAGE3_EWMA_METHODS = ("PCA250-EWMA40", "LH1500-EWMA40", "SRPCA-prior-EWMA40", "GatedSwitch-EWMA40", "GatedHold-EWMA40")
ALL = STAGE1_METHODS + STAGE3_EWMA_METHODS


def _check_returns(frame: pd.DataFrame):
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Return index must be unique increasing and fully finite")
    if frame.shape[1] != 25:
        raise ValueError("FF25 expected")


def stage3_oos(returns: pd.DataFrame, *, first_period: str, last_period: str,
               sr_lambda: float, stage3: Stage3Config = Stage3Config(),
               start_state_period: str = "2012-01") -> pd.DataFrame:
    """Evaluate [first,last], compute state from start_state_period without OOS peek.

    `start_state_period=2012-01` is the fixed warmup at which all gate policies
    were initialized; chronological warmup uses only past information.
    """
    _check_returns(returns)
    prior = fixed_ff25_economic_prior()
    cfg0 = EvalConfig()
    if int(first_period[:4]) < 2012:
        raise ValueError("use only periods >=2012 for fair evaluation")
    holding = None
    records = []
    months = returns.loc[start_state_period + "-01":last_period+"-31"]
    for period, x in months.groupby(months.index.to_period("M"), sort=True):
        key = str(period)
        if key < start_state_period or key > last_period:
            continue
        first_future = x.index[0]
        past = returns.loc[returns.index < first_future]
        if len(past) < stage3.long_window:
            raise ValueError("insufficient history")
        asof = past.index[-1]
        arr = past.iloc[-stage3.long_window:].to_numpy()
        predictions = make_ewma_factor_forecasts(
            arr, stage3, prior=prior, sr_lambda=sr_lambda, held_basis=holding)
        # State changing on *current prior month's* history; no future returns.
        active_held_basis = predictions["_hold_next_basis"]
        # GatedHold uses the current pre-decision trigger, immediately updates
        # the basis for this forecast, and otherwise retains prior basis.
        if key >= first_period:
            simple = covariance_at(returns, asof, k=stage3.k, config=cfg0)
            for method in ALL:
                sigma = simple[method] if method in STAGE1_METHODS else predictions[method]
                scores = score_forecast(sigma, x.to_numpy())
                records.append({"period":key,"year":int(period.year),"as_of":str(asof.date()),
                                "first_oos":str(first_future.date()),
                                "last_oos":str(x.index[-1].date()),
                                "method": method,"k":stage3.k if "PCA" in method or "Gated" in method else None,
                                "sr_lambda":sr_lambda if method=="SRPCA-prior-EWMA40" else None,
                                "flag":bool(predictions["_alert"]), **scores})
        holding = active_held_basis
    return pd.DataFrame(records)


def tune_sr_lambda(returns: pd.DataFrame, cfg: Stage3Config) -> tuple[float, pd.DataFrame]:
    """Choose lambda using 2012--2017 *only*. No 2018--2025 labels read."""
    truncated = returns.loc[:"2017-12-31"]
    rows=[]
    for lam in cfg.sr_lambda_grid:
        df=stage3_oos(truncated, first_period="2012-01", last_period="2017-12",sr_lambda=lam, stage3=cfg)
        sub=df.loc[df.method=="SRPCA-prior-EWMA40"]
        rows.append({"sr_lambda":lam,"mean_validation_gaussian_loss":sub.loss_sum.sum()/sub.n_days.sum(),
                    "n_months":len(sub),"n_days":int(sub.n_days.sum())})
    tab = pd.DataFrame(rows)
    best = float(tab.sort_values(["mean_validation_gaussian_loss","sr_lambda"]).iloc[0].sr_lambda)
    return best, tab


def aggregate_oos(monthly: pd.DataFrame) -> pd.DataFrame:
    scopes=[("full_2018_2025",monthly),("2018_2020",monthly.loc[monthly.year.between(2018,2020)]),
            ("2022_2023",monthly.loc[monthly.year.between(2022,2023)])]
    scopes.extend((str(y),monthly.loc[monthly.year==y]) for y in range(2018,2026))
    records=[]
    for scope, part in scopes:
        for method in ALL:
            a=part.loc[part.method==method]
            if a.empty:
                raise RuntimeError(f"missing {scope}/{method}")
            n=int(a.n_days.sum())
            pred=float(a.predict_variance_sum.sum()); actual=float(a.realized_squared_sum.sum())
            records.append({"scope":scope,"method":method,"n_months":len(a),"n_days":n,
                            "oos_gaussian_cov_loss":float(a.loss_sum.sum()/n),
                            "ew_vol_calibration_realized_over_predicted":float(np.sqrt(actual/pred)),
                            "ew_abs_calibration_error":abs(float(np.sqrt(actual/pred))-1),
                            "as_of_first":str(a.as_of.iloc[0]),"last_oos":str(a.last_oos.iloc[-1])})
    ans=pd.DataFrame(records)
    vals=ans.loc[ans.method=="LedoitWolf-250"].set_index("scope").oos_gaussian_cov_loss
    ans["loss_minus_LW250"]=ans.apply(lambda r:r.oos_gaussian_cov_loss-vals.loc[r.scope],axis=1)
    return ans
