"""Revision Step 3: strictly post hoc economic-accounting diagnostics.

This module combines FROZEN outputs without tuning, replacing, or recomputing
any primary research model. Bootstrap intervals are descriptive and exploratory.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.eval.stage4_inference import circular_block_indices

MAIN_N_DAYS = 2011
MAIN_N_MONTHS = 96


def three_level_table(full: pd.DataFrame, ew: pd.DataFrame, gm: pd.DataFrame) -> pd.DataFrame:
    if not {'scope','method','n_days','n_months','oos_gaussian_cov_loss'}.issubset(full.columns):
        raise ValueError('full matrix source schema incomplete')
    full=full.loc[full.scope.eq('full_2018_2025'),['method','n_days','n_months','oos_gaussian_cov_loss']].copy()
    if full.method.nunique()!=9 or len(full)!=9 or full.n_days.nunique()!=1 or full.n_days.iloc[0]!=MAIN_N_DAYS:
        raise ValueError('frozen full matrix model set/date coverage not as expected')
    if len(ew)!=9 or ew.method.nunique()!=9 or not set(ew.method)==set(full.method):
        raise ValueError('one-dimensional EW forecast model mismatch')
    gm=gm.loc[gm.total_cost_bps_per_side.eq(10)].copy()
    if gm.method.nunique()!=10 or not set(full.method).issubset(set(gm.method)):
        raise ValueError('GMVP model set mismatch')
    if not gm.n_days.eq(MAIN_N_DAYS).all() or not gm.n_months.eq(MAIN_N_MONTHS).all():
        raise ValueError('GMVP dates mismatch')
    cols=['method','annualized_realized_vol_gross','annualized_predicted_vol',
          'realized_over_predicted_risk_ratio','annual_one_way_turnover','cagr_gross',
          'cagr_net','max_drawdown_net','total_trading_cost_fraction']
    out=(full.merge(ew,on='method',validate='one_to_one')
             .merge(gm[cols],on='method',validate='one_to_one'))
    if not out.n_days_x.eq(out.n_days_y).all() or not out.n_months_x.eq(out.n_months_y).all():
        raise ValueError('EW and full matrix observation mismatch')
    out=out.rename(columns={
        'n_days_x':'n_evaluation_days', 'n_months_x':'n_evaluation_months',
        'oos_gaussian_cov_loss':'full25_mean_daily_gaussian_loss_lower_better',
        'daily_ew_qlike':'fixed_ew_mean_daily_gaussian_variance_score_lower_better',
        'daily_ew_variance_mse':'fixed_ew_mean_daily_squared_variance_error_lower_better',
        'ew_std_ratio':'fixed_ew_realized_over_predicted_risk_ratio',
        'annualized_realized_vol_gross':'gmvp_realized_annualized_vol_gross',
        'annualized_predicted_vol':'gmvp_predicted_annualized_vol',
        'realized_over_predicted_risk_ratio':'gmvp_realized_over_predicted_risk_ratio',
        'annual_one_way_turnover':'gmvp_annual_half_l1_turnover',
        'cagr_gross':'gmvp_gross_cagr','cagr_net':'gmvp_10bps_net_cagr',
        'max_drawdown_net':'gmvp_10bps_max_drawdown',
        'total_trading_cost_fraction':'gmvp_sum_daily_cost_return_units_10bps'})
    out=out.drop(columns=['n_days_y','n_months_y'])
    cols={'full25_mean_daily_gaussian_loss_lower_better':'rank_full25',
          'fixed_ew_mean_daily_gaussian_variance_score_lower_better':'rank_fixed_ew',
          'gmvp_realized_annualized_vol_gross':'rank_gmvp_gross_vol'}
    for c,rank in cols.items():
        out[rank]=out[c].rank(method='min',ascending=True).astype(int)
    return out.sort_values('rank_full25').reset_index(drop=True)


def _month_sums(daily: pd.DataFrame, method: str) -> pd.DataFrame:
    s=daily.loc[daily.method.eq(method)].copy()
    if s.duplicated('date').any():
        raise ValueError('duplicate daily returns')
    g=s.groupby('period',sort=True).gross_return
    a=pd.DataFrame({'n_days':g.size(),'sum_return':g.sum(),
                    'sum_square':g.apply(lambda x:float(np.square(x.to_numpy()).sum()))})
    if len(a)!=MAIN_N_MONTHS or a.n_days.sum()!=MAIN_N_DAYS:
        raise ValueError('missing monthly aligned returns')
    return a


def _annual_vol(ns: np.ndarray, sr: np.ndarray, ss: np.ndarray) -> np.ndarray:
    """Sample standard deviation × sqrt(252) from sufficient statistics."""
    n=np.asarray(ns,dtype=float)
    if np.any(n<2):
        raise ValueError('need >=2 daily returns')
    raw=np.maximum((ss-sr**2/n)/(n-1),0.)
    return np.sqrt(raw*252.)


def paired_portfolio_vol_bootstrap(daily: pd.DataFrame, pairs: tuple[tuple[str,str],...],
                                   *, blocks: tuple[int,...]=(6,3,12),draws:int=5000,seed:int=20261108)->pd.DataFrame:
    """Paired calendar-month moving-block resampling; preserve whole-month sufficient stats.

    Estimates annualized gross realized volatility DIFFERENCES, not significance of
    strategies' expected future returns; intervals are exploratory and post hoc.
    """
    stats={name:_month_sums(daily,name) for pair in pairs for name in pair}
    out=[]
    for block in blocks:
        idx=circular_block_indices(MAIN_N_MONTHS,block,draws,np.random.default_rng(seed+block))
        for a,b in pairs:
            xa,xb=stats[a].align(stats[b],join='inner',axis=0)
            if len(xa)!=MAIN_N_MONTHS or not np.array_equal(xa.n_days.to_numpy(),xb.n_days.to_numpy()):
                raise ValueError('unequal paired OOS date coverage')
            n=xa.n_days.to_numpy()
            sum_a,ss_a=xa.sum_return.to_numpy(),xa.sum_square.to_numpy()
            sum_b,ss_b=xb.sum_return.to_numpy(),xb.sum_square.to_numpy()
            ref=float(_annual_vol(n.sum(),sum_a.sum(),ss_a.sum())-_annual_vol(n.sum(),sum_b.sum(),ss_b.sum()))
            count=n[idx].sum(axis=1)
            differences=(_annual_vol(count,sum_a[idx].sum(axis=1),ss_a[idx].sum(axis=1))-
                         _annual_vol(count,sum_b[idx].sum(axis=1),ss_b[idx].sum(axis=1)))
            lo,hi=np.percentile(differences,[2.5,97.5])
            out.append({'comparison':f'{a} - {b}','model_a':a,'model_b':b,
                        'metric':'gross_realized_ann_std_diff', 'units':'decimal annual volatility',
                        'observed_a_minus_b':ref,'ci95_lo':float(lo),'ci95_hi':float(hi),
                        'bootstrap_probability_a_minus_b_positive':float((differences>0).mean()),
                        'block_months':block,'draws':draws,'seed':seed+block,
                        'evidence':'POSTHOC_EXPLORATORY_NOT_CONFIRMATORY',
                        'n_months':MAIN_N_MONTHS,'n_days':MAIN_N_DAYS})
    return pd.DataFrame(out)


def paired_score_bootstrap(monthly: pd.DataFrame, *, value_col: str,
                           pairs: tuple[tuple[str,str],...],blocks=(6,3,12),
                           draws=5000,seed=20261108,label='metric') -> pd.DataFrame:
    """Difference of average DAILY scores with paired calendar month blocks."""
    required={'period','method','n_days',value_col}
    if not required.issubset(monthly.columns): raise ValueError('missing required columns')
    if monthly.duplicated(['period','method']).any(): raise ValueError('duplicate rows')
    pivot=monthly.pivot(index='period',columns='method',values=value_col).sort_index()
    days=monthly.groupby('period').n_days.agg(['first','nunique']).reindex(pivot.index)
    if len(pivot)!=MAIN_N_MONTHS or (days['nunique']!=1).any() or days['first'].sum()!=MAIN_N_DAYS:
        raise ValueError('bad month/day matching')
    d=days['first'].to_numpy()
    rows=[]
    for block in blocks:
        idx=circular_block_indices(len(pivot),block,draws,np.random.default_rng(seed+block))
        for a,b in pairs:
            delta=(pivot[a]-pivot[b]).to_numpy()
            if not np.isfinite(delta).all(): raise ValueError('missing score')
            samples=delta[idx].sum(axis=1)/d[idx].sum(axis=1)
            lo,hi=np.quantile(samples,[.025,.975])
            rows.append({'comparison':f'{a} - {b}','model_a':a,'model_b':b,
                         'metric':label, 'units':'mean daily score difference',
                         'observed_a_minus_b':float(delta.sum()/d.sum()),
                         'ci95_lo':float(lo),'ci95_hi':float(hi),
                         'bootstrap_probability_a_minus_b_positive':float((samples>0).mean()),
                         'block_months':block,'draws':draws,'seed':seed+block,
                         'evidence':'POSTHOC_EXPLORATORY_NOT_CONFIRMATORY',
                         'n_months':MAIN_N_MONTHS,'n_days':MAIN_N_DAYS})
    return pd.DataFrame(rows)
