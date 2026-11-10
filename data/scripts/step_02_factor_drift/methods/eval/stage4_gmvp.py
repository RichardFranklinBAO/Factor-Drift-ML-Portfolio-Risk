"""Past-only monthly covariance predictions, capped no-short GMVP and buy/hold drift.

The 25 FF value-weighted style-sort portfolios are synthetic return series,
not necessarily investable securities. Costs are hypothetical sensitivity only.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from src.models.stage3 import Stage3Config,fixed_ff25_economic_prior,make_ewma_factor_forecasts
from src.eval.stage3_eval import ALL, STAGE1_METHODS
from src.eval.walk_forward import covariance_at,EvalConfig,score_forecast

@dataclass(frozen=True)
class EconomicConfig:
    per_asset_cap: float=0.15
    base_cost_bps_one_way: float=10.0
    annualization: int=252
    initial_wealth: float=1.0


def gmvp_weights(sigma: np.ndarray, *, cap: float=0.15) -> np.ndarray:
    sigma=np.asarray(sigma, float)
    n=len(sigma)
    if sigma.shape!=(n,n) or not np.isfinite(sigma).all() or cap<1/n or cap>1:
        raise ValueError("invalid covariance or infeasible cap")
    if np.linalg.eigvalsh(sigma).min()<=0:
        raise ValueError("requires SPD covariance")
    scale=1./max(float(np.trace(sigma)/n),1e-10)
    q=0.5*(sigma+sigma.T)*scale
    init=np.full(n,1/n)
    sol=minimize(lambda w:float(w@q@w),init,jac=lambda w:2*q@w,
                 method="SLSQP",bounds=[(0.,cap)]*n,
                 constraints=[{"type":"eq","fun":lambda w:float(w.sum()-1),
                               "jac":lambda w:np.ones(n)}],
                 options={"maxiter":300,"ftol":1e-12})
    if not sol.success or abs(sol.x.sum()-1)>1e-7 or sol.x.min()< -1e-8 or sol.x.max()>cap+1e-7:
        raise RuntimeError(f"GMVP SLSQP did not satisfy constraints: {sol.message}")
    return np.asarray(sol.x,float)


def drift_after_return(weights: np.ndarray, returns: np.ndarray) -> tuple[float,np.ndarray]:
    if np.any(returns<=-1) or not np.isfinite(returns).all():
        raise ValueError("loss below -100% or nonfinite")
    gross=float(weights@returns)
    updated=weights*(1+returns)/(1+gross)
    return gross, updated


def one_way_turnover(target: np.ndarray, current: np.ndarray) -> float:
    return float(0.5*np.abs(np.asarray(target)-np.asarray(current)).sum())


def total_return_stats(daily: pd.DataFrame, monthly: pd.DataFrame,
                       *, cost_bps: float, ann_days: int=252) -> pd.DataFrame:
    rows=[]
    for method,g in daily.groupby("method",sort=False):
        g=g.sort_values("date"); m=monthly[monthly.method==method]
        gross=g.gross_return.to_numpy(); cost=(g.trading_cost_base.to_numpy()*(cost_bps/10.0))
        net=gross-cost
        if np.any(1+net<=0):
            raise RuntimeError("nonpositive strategy NAV")
        net_nav=np.cumprod(1+net); gross_nav=np.cumprod(1+gross)
        n=len(g)
        pred=g.predicted_daily_variance.sum()
        actual=np.square(gross).sum()
        # Predicted volatility uses time-varying pre-return drift weights.
        # Realized ratio uses uncentered mean squared returns, as prior stages.
        ratio=float(np.sqrt(actual/pred))
        max_dd=float((net_nav/np.maximum.accumulate(np.r_[1,net_nav])[1:]-1).min())
        rows.append({"method":method,"n_days":n,"n_months":len(m),"asset_cap":m.asset_cap.iloc[0],
           "annualized_realized_vol_gross":float(np.std(gross,ddof=1)*np.sqrt(ann_days)),
           "annualized_realized_vol_net":float(np.std(net,ddof=1)*np.sqrt(ann_days)),
           "annualized_predicted_vol":float(np.sqrt(pred/n*ann_days)),
           "realized_over_predicted_risk_ratio":ratio,
           "annualized_mean_return_gross":float(np.mean(gross)*ann_days),
           "annualized_mean_return_net":float(np.mean(net)*ann_days),
           "cagr_gross":float(gross_nav[-1]**(ann_days/n)-1),
           "cagr_net":float(net_nav[-1]**(ann_days/n)-1),
           "max_drawdown_net":max_dd,
           "mean_monthly_half_l1_turnover":float(m.turnover_half_l1.mean()),
           "annual_one_way_turnover":float(m.turnover_half_l1.sum()/(n/ann_days)),
           "total_trading_cost_fraction":float(cost.sum()),
           "total_cost_bps_per_side":float(cost_bps),
           "terminal_wealth_net":float(net_nav[-1])})
    return pd.DataFrame(rows)


def run_economic_eval(returns: pd.DataFrame, *, cfg: EconomicConfig=EconomicConfig(),
                      first_month: str="2018-01",last_month: str="2025-12",
                      sr_lambda: float=0.05, stage3: Stage3Config=Stage3Config()
                      ) -> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame,dict]:
    if returns.shape[1]!=25 or not np.isfinite(returns.to_numpy()).all():
        raise ValueError("invalid FF25 panel")
    if not returns.index.is_unique or not returns.index.is_monotonic_increasing:
        raise ValueError("date index invalid")
    if not (0 < cfg.per_asset_cap <= 1 and cfg.per_asset_cap*25>=1):
        raise ValueError("cap infeasible")
    prior=fixed_ff25_economic_prior(); held=None
    months=returns.loc["2012-01-01":last_month+"-31"]
    prev={m:np.full(25,1/25) for m in (*ALL,"EqualWeight-25")}
    monthly_rows=[]; daily_rows=[]; fidelity=[]
    for period,x in months.groupby(months.index.to_period("M"),sort=True):
        label=str(period)
        past=returns.loc[returns.index<x.index[0]]
        if len(past)<stage3.long_window: raise RuntimeError("insufficient past")
        asof=past.index[-1]
        pred=make_ewma_factor_forecasts(past.iloc[-stage3.long_window:].to_numpy(),stage3,
                prior=prior,sr_lambda=sr_lambda,held_basis=held)
        held=pred["_hold_next_basis"]
        if label<first_month or label>last_month: continue
        sigmas=covariance_at(returns,asof,k=stage3.k,config=EvalConfig())
        for m in ALL[len(STAGE1_METHODS):]: sigmas[m]=pred[m]
        sigmas["EqualWeight-25"]=sigmas["LedoitWolf-250"] # only for its risk forecast; portfolio is equal weights.
        ret=x.to_numpy()
        for method,sigma in sigmas.items():
            target=np.full(25,1/25) if method=="EqualWeight-25" else gmvp_weights(sigma,cap=cfg.per_asset_cap)
            turnover=one_way_turnover(target,prev[method])
            # Cost = sum(abs(delta_i))*10bp, i.e. 2*half-L1-turnover*0.001.
            one_time_cost=2*turnover*cfg.base_cost_bps_one_way/10000.
            weights=target.copy()
            for j,(day,r) in enumerate(zip(x.index,ret)):
                pre=weights.copy()
                predicted_var=float(pre@sigma@pre)
                gross,weights=drift_after_return(pre,r)
                daily_rows.append({"date":str(day.date()),"period":label,"method":method,
                    "gross_return":gross,"predicted_daily_variance":predicted_var,
                    "trading_cost_base":one_time_cost if j==0 else 0.0,
                    "as_of":str(asof.date())})
            prev[method]=weights
            monthly_rows.append({"period":label,"as_of":str(asof.date()),"method":method,
                "n_days":len(x),"asset_cap":cfg.per_asset_cap,
                "turnover_half_l1":turnover,"trade_cost_10bps":one_time_cost,
                "min_weight_posttrade":float(target.min()),"max_weight_posttrade":float(target.max()),
                "forecast_daily_vol_posttrade":float(np.sqrt(target@sigma@target))})
            if method!="EqualWeight-25":
                score=score_forecast(sigma,ret)
                fidelity.append({"period":label,"method":method,"loss_sum":score["loss_sum"]})
    daily=pd.DataFrame(daily_rows); monthly=pd.DataFrame(monthly_rows)
    fidelity=pd.DataFrame(fidelity)
    summaries=[]
    for bps in (0.,10.,25.):
        summaries.append(total_return_stats(daily,monthly,cost_bps=bps,ann_days=cfg.annualization))
    summary=pd.concat(summaries,ignore_index=True)
    meta={"return_structure":"value-weighted FF25 hypothetical style portfolios, not directly-tradable ETFs",
          "as_of":"previous observed month-end; no in-month future in covariance or weight decision",
          "weight_drift":"daily post-return buy-and-hold drift; rebalanced monthly; cap enforced at decision day only",
          "turnover":"0.5 sum absolute(target - prev weights after last month's return)",
          "transaction_cost":"2 * one_way_turnover * 10bp; initial equal-weight funding; 0/10/25 bp scenarios; first day deduction",
          "primary_cost_bps_per_dollar_each_side":10.0,"asset_cap":cfg.per_asset_cap,
          "reproducible_seed":"all deterministic apart from separate block bootstrap"}
    return daily,monthly,summary,{"meta":meta,"fidelity":fidelity}
