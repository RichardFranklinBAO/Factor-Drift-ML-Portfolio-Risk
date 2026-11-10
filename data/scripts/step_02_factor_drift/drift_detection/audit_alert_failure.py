"""Step 2 only: as-of, frozen-model attribution of seven FF25 alert months.

No estimation parameter or Stage 1--4 outputs are changed by this script.

Usage:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    python -m scripts.step_02_factor_drift.drift_detection.audit_alert_failure --zip /path/to/25_Portfolios_5x5_Daily_CSV.zip

Results are *post hoc descriptive accounting* of previously seen 2018--2025 OOS
returns, never independent out-of-sample evidence of a new procedure.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular, eigh as generalized_eigh
from threadpoolctl import threadpool_limits

from src.data.load_french import parse_official_zip
from src.models.stage3 import (Stage3Config, fixed_ff25_economic_prior,
                               make_ewma_factor_forecasts)
from src.eval.walk_forward import EvalConfig, covariance_at, score_forecast
from src.diagnostics.subspace import diagnostic_at, DriftConfig

ROOT = Path(__file__).resolve().parents[3]
REFERENCE_SHA256 = '820936bd308756c3f66afbb211c9a2a929fed5f8fcf6253fc8a1dfbe2f7c7276'
SWITCH = 'GatedSwitch-EWMA40'
LONG = 'LH1500-EWMA40'
LW = 'LedoitWolf-250'
PRIMARY = (SWITCH, LONG, LW)
ATOL_LOSS = 1e-7


def ensure_close(actual: float, expected: float, *, tol: float = ATOL_LOSS, label: str = '') -> None:
    if not np.isclose(actual, expected, atol=tol, rtol=0):
        raise AssertionError(f'{label}: computed {actual:.14g} != frozen {expected:.14g}, tol={tol}')


def gaussian_daily_decomposition(sigma: np.ndarray, r: np.ndarray) -> pd.DataFrame:
    """Each day's score = logdet Sigma + r' Sigma^-1 r; zero conditional mean.

    Returns *signed* logdet (often negative); comparison of two models is
    always a matched-sample comparison in the same 25-dimensional units.
    """
    sigma = np.asarray(sigma, dtype=float)
    r = np.asarray(r, dtype=float)
    if sigma.ndim != 2 or sigma.shape[0] != sigma.shape[1] or r.ndim != 2 or r.shape[1] != len(sigma):
        raise ValueError('inconsistent sigma or return matrix')
    chol = np.linalg.cholesky(sigma)
    logdet = float(2 * np.log(np.diag(chol)).sum())
    transformed = solve_triangular(chol, r.T, lower=True, check_finite=True)
    quad = np.sum(transformed * transformed, axis=0)
    out = pd.DataFrame({'logdet': np.repeat(logdet, len(r)), 'quadratic': quad})
    out['gaussian_loss'] = out.logdet + out.quadratic
    return out


def eigenmode_penalties(sigma: np.ndarray, returns: np.ndarray) -> pd.DataFrame:
    """Each row explains quadratic penalty in ONE model's own covariance basis."""
    vals, vecs = np.linalg.eigh(sigma)  # ascending variance
    if vals.min() <= 0:
        raise ValueError('covariance is not SPD')
    projection = np.asarray(returns) @ vecs
    total = (projection * projection).sum(axis=0) / vals
    return pd.DataFrame({'ascending_variance_rank': np.arange(1, len(vals)+1),
                         'forecast_eigenvalue_daily_variance': vals,
                         'projection_realized_squared_sum': (projection * projection).sum(axis=0),
                         'quadratic_contribution_sum': total,
                         'quadratic_contribution_share': total / total.sum()})


def precision_difference_modes(sigma_switch: np.ndarray, sigma_long: np.ndarray,
                               future: np.ndarray) -> pd.DataFrame:
    """Exact signed decomposition of quadratic DIFFERENCE in a COMMON basis.

    Let Delta = Sigma_switch^-1 - Sigma_long^-1. For its eigensystem
    (lambda_j,u_j), the j-th contribution is
    lambda_j * sum_t (r_t'u_j)^2 and the signed sum equals the difference
    in total quadratic penalties. These modes are statistical, NOT
    identified 'economic factors'.
    """
    n = sigma_switch.shape[0]
    delta = np.linalg.solve(sigma_switch, np.eye(n)) - np.linalg.solve(sigma_long, np.eye(n))
    delta = (delta + delta.T) / 2
    values, basis = np.linalg.eigh(delta)
    sq = np.square(np.asarray(future) @ basis).sum(axis=0)
    contributions = values * sq
    order = np.argsort(np.abs(contributions))[::-1]
    return pd.DataFrame({
        'rank_abs_contribution': np.arange(1, n+1),
        'signed_precision_diff_eigenvalue': values[order],
        'realized_projection_squared_sum': sq[order],
        'quadratic_difference_contribution': contributions[order],
        'sign': np.where(contributions[order] >= 0, 'raises_gate_loss', 'lowers_gate_loss')
    })


def build_event_table(monthly: pd.DataFrame, diag: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, float]:
    """Strictly 96 matched months x 9 models; alerts predate outcomes."""
    sub = monthly.loc[monthly.method.isin((SWITCH, LONG))].copy()
    if sub.period.nunique() != 96 or len(sub) != 192 or not sub.groupby('period').method.nunique().eq(2).all():
        raise AssertionError('frozen 96-month pair structure missing')
    frozen = sub.pivot(index='period', columns='method', values='loss_sum')
    permonth = frozen[SWITCH] - frozen[LONG]
    nday = sub[sub.method == SWITCH].set_index('period').n_days
    flags = sub[sub.method == SWITCH].set_index('period').flag
    assert len(nday) == len(flags) == 96
    if not np.allclose(permonth.loc[~flags], 0.0, atol=1e-12, rtol=0):
        raise AssertionError('gated switch differs from long model in nonalert months')
    diag_test = diag.loc[diag.phase == 'test'].set_index('period')
    if len(diag_test) != 96 or not flags.equals(diag_test.loc[flags.index, 'flag_high_distance']):
        raise AssertionError('Stage 3 alert flags disagree with frozen Stage 2')
    events = sub.loc[(sub.method == SWITCH) & (sub.flag)].copy().set_index('period')
    events = events.join(diag_test[['projector_distance', 'short_eigengap_ratio',
                                    'long_eigengap_ratio', 'recent_ew_vol_annualized']])
    assert len(events) == 7
    events['frozen_threshold'] = threshold
    events['distance_above_threshold'] = events.projector_distance - threshold
    events['choice_on_alert'] = 'PCA250 short-window basis + fixed EWMA40 factor risk'
    events['reference_choice'] = 'LH1500 long-window basis + fixed EWMA40 factor risk'
    events['gate_loss_sum'] = frozen.loc[events.index, SWITCH]
    events['long_loss_sum'] = frozen.loc[events.index, LONG]
    events['gate_minus_long_loss_sum'] = permonth.loc[events.index]
    events['gate_minus_long_loss_daily_avg'] = (permonth / nday).loc[events.index]
    events['full_period_net_excess_share'] = permonth.loc[events.index] / permonth.sum()
    events = events.reset_index().rename(columns={'as_of':'decision_date', 'first_oos':'first_realization',
                                                   'last_oos':'last_realization'})
    selected = ['period','decision_date','first_realization','last_realization','n_days',
                'projector_distance','frozen_threshold','distance_above_threshold',
                'short_eigengap_ratio','long_eigengap_ratio','recent_ew_vol_annualized',
                'choice_on_alert','reference_choice','gate_loss_sum','long_loss_sum',
                'gate_minus_long_loss_sum','gate_minus_long_loss_daily_avg','full_period_net_excess_share']
    return events[selected], float(permonth.sum())


def asof_forecasts(returns: pd.DataFrame, asof: pd.Timestamp, cfg: Stage3Config,
                   sr_lambda: float) -> dict[str, np.ndarray]:
    history = returns.loc[returns.index <= asof]
    if history.empty or history.index[-1] != asof:
        raise ValueError('asof date is not a trading day')
    recent = history.iloc[-cfg.long_window:].to_numpy()
    forecasts = make_ewma_factor_forecasts(recent, cfg,
                                           prior=fixed_ff25_economic_prior(),
                                           sr_lambda=sr_lambda, held_basis=None)
    forecasts[LW] = covariance_at(returns, asof, k=cfg.k, config=EvalConfig())[LW]
    return forecasts


def build_components(frame: pd.DataFrame, forecast: dict[str, np.ndarray],
                     target: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in PRIMARY:
        sigma = forecast[model]
        perday = gaussian_daily_decomposition(sigma, frame.to_numpy())
        for date, values in zip(frame.index, perday.to_dict('records')):
            rows.append({'aggregation': 'daily', 'method': model, 'date': date.date().isoformat(),
                         'n_days': 1, **values})
        total = perday[['logdet','quadratic','gaussian_loss']].sum()
        rows.append({'aggregation': 'monthly', 'method': model, 'date': '2020-03',
                     'n_days': len(frame), **total.to_dict()})
        original = target.loc[target.method == model]
        if len(original) != 1:
            raise AssertionError(f'March target missing {model}')
        ensure_close(total.gaussian_loss, float(original.iloc[0].loss_sum), label=f'March loss {model}')
        score = score_forecast(sigma, frame.to_numpy())
        ensure_close(total.gaussian_loss, score['loss_sum'], label=f'March scoring function {model}')
    return pd.DataFrame(rows)


def chart_events(events: pd.DataFrame, dest: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = events.period.tolist()
    vals = events.gate_minus_long_loss_sum.to_numpy()
    fig, axes = plt.subplots(2, 1, figsize=(10.7,7.3), layout='constrained')
    colors = ['#B85D4C' if v>0 else '#3B8B8B' for v in vals]
    axes[0].bar(labels, vals, color=colors, width=.67)
    axes[0].axhline(0,color='0.3',linewidth=.8)
    axes[0].set_ylabel('Gated Switch minus long PCA (sum)')
    axes[0].set_title('Frozen FF25 model: alert-month excess Gaussian loss (2018–2025)')
    axes[0].tick_params(axis='x', rotation=20)
    axes[0].grid(axis='y',alpha=.2)
    keep = events.period != '2020-03'
    axes[1].bar(events.loc[keep,'period'], events.loc[keep,'gate_minus_long_loss_sum'],
                color=np.array(colors)[keep.to_numpy()],width=.67)
    axes[1].axhline(0,color='0.3',linewidth=.8)
    axes[1].set_ylabel('Sum (March 2020 omitted for scale)')
    axes[1].set_title('Other six alert months — visualization only, not a re-estimated result')
    axes[1].tick_params(axis='x', rotation=20)
    axes[1].grid(axis='y',alpha=.2)
    fig.savefig(dest,dpi=180)
    plt.close(fig)


def chart_components(components: pd.DataFrame, dest: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    mon = components.loc[components.aggregation=='monthly'].set_index('method').loc[list(PRIMARY)]
    fig, axes = plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    labels=['Gated Switch','Long PCA + EWMA','Ledoit–Wolf']
    colors=['#B85D4C','#3A7691','#6A8B5E']
    for i,comp in enumerate(('logdet','quadratic')):
        axes[i].bar(labels,mon[comp],color=colors,width=.7)
        axes[i].tick_params(axis='x',rotation=20)
        axes[i].set_ylabel('March 2020 summed '+comp+' (Gaussian score)')
        axes[i].set_title('Signed logdet penalty' if i==0 else 'Nonnegative Mahalanobis penalty')
        axes[i].grid(axis='y',alpha=.2)
    fig.suptitle('Identical 22 realized days; all forecasts fixed as of Feb 28, 2020',fontweight='bold')
    fig.savefig(dest,dpi=190)
    plt.close(fig)


def chart_direction_modes(modes: pd.DataFrame, dest: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    top = modes.head(12)
    fig,ax=plt.subplots(figsize=(10.6,5.1),layout='constrained')
    x=np.arange(len(top))
    v=top.quadratic_difference_contribution.to_numpy()
    ax.bar(x,v,color=['#B85D4C' if z>=0 else '#3B8B8B' for z in v])
    ax.axhline(0,color='0.4',lw=.8)
    ax.set_xticks(x,[str(i) for i in top.rank_abs_contribution])
    ax.set_xlabel('Eigenmodes of precision difference, sorted by absolute contribution')
    ax.set_ylabel('Signed March total contribution')
    ax.set_title('Which statistical directions drive the switch–long quadratic loss gap?')
    ax.grid(axis='y',alpha=.2)
    fig.savefig(dest,dpi=190)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--zip',required=True,type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs')
    args = parser.parse_args()
    raw, meta = parse_official_zip(args.zip)
    if meta['zip_sha256'] != REFERENCE_SHA256:
        raise AssertionError('Not the frozen official FF25 ZIP')
    sample = raw.loc['2000-01-01':'2025-12-31']
    if len(sample)!=6539 or sample.shape[1]!=25 or not np.isfinite(sample.to_numpy()).all():
        raise AssertionError('Different from frozen FF25 data scope')
    tab = ROOT/'outputs/tables'
    monthly = pd.read_csv(tab/'stage3_monthly_oos.csv')
    diagnostics = pd.read_csv(tab/'factor_drift_monthly.csv')
    fixed = json.loads((ROOT/'outputs/reports/frozen_drift_threshold.json').read_text())
    cfg = Stage3Config(gate_threshold=float(fixed['distance_threshold']))
    lambda_cfg = json.loads((ROOT/'outputs/reports/stage3_machine_summary.json').read_text())
    sr_lambda = float(lambda_cfg['sr_lambda_selected'])
    assert cfg.k == 5 and cfg.short_window==250 and cfg.long_window==1500 and cfg.half_life_days==40
    out = args.output
    for sub in ('tables','figures','reports'):
        (out/sub).mkdir(parents=True,exist_ok=True)

    events, period_total = build_event_table(monthly,diagnostics,cfg.gate_threshold)
    ensure_close(period_total,2594.9881258932182,tol=1e-6,label='96-month net excess loss')
    march_extra = float(events.loc[events.period=='2020-03','gate_minus_long_loss_sum'].iloc[0])
    ensure_close(march_extra,2478.9216859,tol=1e-5,label='March 2020 extra loss')
    events.to_csv(out/'tables/alert_event_attribution.csv',index=False,float_format='%.14g')
    summaries = []
    eigens=[]
    common_modes=None
    march_info = {}
    geometry = {}
    pair_daily = None
    with threadpool_limits(limits=1):
        for _,evt in events.iterrows():
            asof=pd.Timestamp(evt.decision_date)
            current=sample.loc[evt.first_realization:evt.last_realization]
            assert len(current)==int(evt.n_days) and asof < current.index[0]
            fc=asof_forecasts(sample,asof,cfg,sr_lambda)
            if not bool(fc['_alert']):
                raise AssertionError(f'Alert incorrectly absent at {asof}')
            for model in (SWITCH,LONG):
                score=score_forecast(fc[model],current.to_numpy())
                saved=monthly.loc[(monthly.period==evt.period)&(monthly.method==model)].iloc[0]
                ensure_close(score['loss_sum'],float(saved.loss_sum),label=f'{evt.period} {model}')
                ensure_close(score['predict_variance_sum'],float(saved.predict_variance_sum),
                             label=f'{evt.period} {model} EW forecast',tol=1e-12)
            if evt.period == '2020-03':
                lw_orig=monthly.loc[(monthly.period==evt.period)&(monthly.method==LW)].iloc[0]
                ensure_close(score_forecast(fc[LW],current.to_numpy())['loss_sum'],
                             float(lw_orig.loss_sum),label='2020-03 LW')
                d_recomputed = diagnostic_at(sample.loc[:asof].iloc[-1500:].to_numpy(),DriftConfig(k=5))
                ensure_close(d_recomputed['projector_distance'],float(evt.projector_distance),
                             tol=1e-10,label='2020-03 projector')
                comp=build_components(current,fc,monthly.loc[monthly.period=='2020-03'])
                for model in PRIMARY:
                    eig=eigenmode_penalties(fc[model],current.to_numpy())
                    eig.insert(0,'method',model)
                    eigens.append(eig)
                    sums=comp.loc[(comp.aggregation=='monthly')&(comp.method==model)].iloc[0]
                    ensure_close(eig.quadratic_contribution_sum.sum(),float(sums.quadratic),
                                 label=f'eigen quadratic {model}')
                    w=np.ones(25)/25
                    risk_ann=float(np.sqrt(w@fc[model]@w)*np.sqrt(252))
                    e=np.linalg.eigvalsh(fc[model])
                    summaries.append({'method':model,'annualized_predicted_equal_weight_vol':risk_ann,
                                      'min_eigenvalue':float(e[0]),'median_eigenvalue':float(e[12]),
                                      'max_eigenvalue':float(e[-1]),
                                      'spectral_condition_number':float(e[-1]/e[0]),
                                      'covariance_trace':float(np.trace(fc[model]))})
                common_modes = precision_difference_modes(fc[SWITCH],fc[LONG],current.to_numpy())
                daily = comp.loc[comp.aggregation=='daily'].pivot(index='date',columns='method',
                    values=['logdet','quadratic','gaussian_loss'])
                pair_daily = pd.DataFrame({
                    'date':daily.index.to_numpy(),
                    'switch_minus_long_logdet':(daily['logdet'][SWITCH]-daily['logdet'][LONG]).to_numpy(),
                    'switch_minus_long_quadratic':(daily['quadratic'][SWITCH]-daily['quadratic'][LONG]).to_numpy(),
                    'switch_minus_long_total':(daily['gaussian_loss'][SWITCH]-daily['gaussian_loss'][LONG]).to_numpy(),
                    'switch_minus_lw_total':(daily['gaussian_loss'][SWITCH]-daily['gaussian_loss'][LW]).to_numpy()
                })
                ensure_close(pair_daily.switch_minus_long_total.sum(),march_extra,
                             label='March daily paired total',tol=1e-6)
                from src.diagnostics.subspace import pca_loadings
                us = pca_loadings(sample.loc[:asof].iloc[-cfg.short_window:].to_numpy(),cfg.k)[0]
                ul = pca_loadings(sample.loc[:asof].iloc[-cfg.long_window:].to_numpy(),cfg.k)[0]
                cosines = np.linalg.svd(us.T @ ul,compute_uv=False)
                angles=np.rad2deg(np.arccos(np.clip(cosines,-1.0,1.0)))
                rel_diff=float(np.linalg.norm(fc[SWITCH]-fc[LONG],ord='fro') /
                               np.linalg.norm(fc[LONG],ord='fro'))
                generalized = generalized_eigh(fc[SWITCH],fc[LONG],eigvals_only=True)
                realized_ew=np.asarray(current.to_numpy().mean(axis=1))
                geometry = {
                    'subspace_principal_angles_degrees_sorted':angles.tolist(),
                    'relative_forecast_covariance_frobenius_difference':rel_diff,
                    'generalized_switch_variance_to_long_variance_eigen_min':float(generalized.min()),
                    'generalized_switch_variance_to_long_variance_eigen_max':float(generalized.max()),
                    'march_realized_equal_weight_annualized_root_mean_square_return':
                        float(np.sqrt(np.mean(realized_ew**2)*252)),
                    'definition_risk_ratio':'xT Sigma_switch x / xT Sigma_long x; generalized extrema are all possible directions, NOT portfolios attainable under constraints',
                    'directional_interpretation':'descriptive covariance-space disagreement, not proof of economic factor shock'
                }
                sw_quad=comp[(comp.aggregation=='monthly')&(comp.method==SWITCH)].quadratic.iloc[0]
                lo_quad=comp[(comp.aggregation=='monthly')&(comp.method==LONG)].quadratic.iloc[0]
                ensure_close(common_modes.quadratic_difference_contribution.sum(),sw_quad-lo_quad,
                             label='signed common precision modes',tol=1e-6)
                # Forecast must remain exactly unchanged under a post-asof change.
                altered=sample.copy()
                altered.loc[altered.index > asof] = altered.loc[altered.index > asof]*900 + 3
                mod=asof_forecasts(altered,asof,cfg,sr_lambda)
                for model in PRIMARY:
                    assert np.array_equal(mod[model],fc[model]), 'post-asof leakage'
                march_info={'as_of':str(asof.date()),'month_n_days':len(current),
                            'month_first':str(current.index.min().date()),
                            'month_last':str(current.index.max().date()),
                            'distance':d_recomputed['projector_distance'],
                            'frozen_threshold':cfg.gate_threshold,
                            'distance_margin':d_recomputed['projector_distance']-cfg.gate_threshold}
    if common_modes is None or pair_daily is None:
        raise AssertionError('March 2020 missing')
    comp.to_csv(out/'tables/march2020_gaussian_components.csv',index=False,float_format='%.14g')
    pair_daily.to_csv(out/'tables/march2020_daily_paired_loss_differences.csv',index=False,float_format='%.14g')
    (out/'reports/march2020_risk_geometry.json').write_text(json.dumps(geometry,indent=2)+'\n')
    pd.concat(eigens,ignore_index=True).to_csv(out/'tables/march2020_covariance_eigenmodes.csv',index=False,float_format='%.14g')
    common_modes.to_csv(out/'tables/march2020_precision_difference_modes.csv',index=False,float_format='%.14g')
    pd.DataFrame(summaries).to_csv(out/'tables/march2020_covariance_spectra.csv',index=False,float_format='%.14g')
    chart_events(events,out/'figures/alert_event_attribution.png')
    chart_components(comp,out/'figures/march2020_loss_components.png')
    chart_direction_modes(common_modes,out/'figures/march2020_precision_difference_modes.png')
    record = {'status':'PASS', 'analysis':'frozen-model post hoc failure diagnostics, NOT re-tuning',
              'source_zip_sha256':meta['zip_sha256'],'frozen_stage3_k':cfg.k,
              'short_days':cfg.short_window,'long_days':cfg.long_window,
              'half_life_days':cfg.half_life_days,
              'frozen_threshold':cfg.gate_threshold,'sr_lambda_frozen':sr_lambda,
              'n_test_months':96,'n_test_alerts':len(events),
              'all_96_months_gate_minus_long_loss_sum':period_total,
              'march_2020_gate_minus_long_loss_sum':march_extra,
              'march_2020_share_of_NET_full_period_extra':march_extra/period_total,
              'other_months_net_extra':period_total-march_extra,
              'march_2020':march_info,'risk_geometry':geometry,'frozen_month_loss_recomputations':2*len(events)+1,
              'future_mutation_forecasts_unchanged':True,
              'interpretive_scope':'score accounting and spectral diagnostics, no identified economic cause'}
    (out/'reports/step2_machine_audit.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))
    print('MARCH MONTHLY COMPONENTS:\n',comp.loc[comp.aggregation=='monthly'].to_string(index=False))
    print('COV SPECTRUM:\n',pd.DataFrame(summaries).to_string(index=False))
    print('PRECISION-DIFF MODES top 8:\n',common_modes.head(8).to_string(index=False))

if __name__=='__main__':
    main()
