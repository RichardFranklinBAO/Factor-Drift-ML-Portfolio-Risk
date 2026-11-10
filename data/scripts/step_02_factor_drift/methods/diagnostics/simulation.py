"""Known-DGP diagnostic validation with independent calibration and test seeds.

Scenarios: neither, only-volatility-change, only-loading-change, both.
No post-break samples ever enter the threshold calibration.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from src.diagnostics.subspace import DriftConfig, diagnostic_at

SCENARIOS = ("neither", "only-volatility-change", "only-loading-change", "both")


@dataclass(frozen=True)
class SimulationConfig:
    n_assets: int = 25
    k: int = 5
    days: int = 2080
    change_at: int = 1700  # first post-change return at zero-based index 1700
    grid_step: int = 20
    calibration_paths: int = 160
    evaluation_paths: int = 80
    calibration_quantile: float = 0.95
    seed_calibration: int = 11000
    seed_evaluation: int = 31000


def _orthogonal_basis(rng: np.random.Generator, n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    q, _ = np.linalg.qr(rng.standard_normal((n, k + 2)))
    return q[:, :k], q[:, k:k+2]


def generate_returns(seed: int, scenario: str, cfg: SimulationConfig) -> np.ndarray:
    """Known latent subspace; volatility-only changes DO NOT rotate columns.

    Factor strengths are fixed ex ante, two weak components; stochastic daily
    returns iid conditional on the two regimes. The post-change DGP is frozen.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"bad scenario {scenario}")
    rng = np.random.default_rng(seed)
    U, W = _orthogonal_basis(rng, cfg.n_assets, cfg.k)
    loadings0 = U.copy()
    loadings1 = U.copy()
    if scenario in ("only-loading-change", "both"):
        # Two genuine subspace rotations towards previously absent dimensions.
        loadings1[:, -2] = np.cos(np.deg2rad(60)) * U[:, -2] + np.sin(np.deg2rad(60)) * W[:, 0]
        loadings1[:, -1] = np.cos(np.deg2rad(70)) * U[:, -1] + np.sin(np.deg2rad(70)) * W[:, 1]
    strengths = np.array([0.050, 0.037, 0.030, 0.024, 0.019])
    factors = rng.standard_normal((cfg.days, cfg.k)) * strengths
    eps = rng.normal(0.0, 0.012, (cfg.days, cfg.n_assets))
    if scenario in ("only-volatility-change", "both"):
        # Volatility changes are *not* loading rotations.
        scale = np.array([0.85, 1.15, 1.55, 1.75, 2.0])
        factors[cfg.change_at:] *= scale
        eps[cfg.change_at:] *= 1.45
    x = factors @ loadings0.T + eps
    if scenario in ("only-loading-change", "both"):
        x[cfg.change_at:] = factors[cfg.change_at:] @ loadings1.T + eps[cfg.change_at:]
    return x


def diagnostic_grid(x: np.ndarray, cfg: SimulationConfig) -> pd.DataFrame:
    dcfg = DriftConfig(short_window=250, long_window=1500, k=cfg.k)
    records = []
    # t denotes number of observations known to estimator, and decision time.
    for t in range(dcfg.long_window, len(x), cfg.grid_step):
        metrics = diagnostic_at(x[:t], dcfg)
        records.append({"n_past": t, "after_change": bool(t > cfg.change_at), **metrics})
    return pd.DataFrame(records)


def calibrate_simulation(cfg: SimulationConfig) -> tuple[float, float, int]:
    """Independent no-change paths, no evaluation data used.

    Primary threshold: marginal 95th percentile of all decisions.
    Secondary exploratory threshold: 95th percentile of null maxima over
    all *post-change-scheduled* decisions (controls multiple looks per path).
    """
    records = []
    null_max_post = []
    for idx in range(cfg.calibration_paths):
        x = generate_returns(cfg.seed_calibration + idx, "neither", cfg)
        sample = diagnostic_grid(x, cfg)
        records.extend(sample.projector_distance.to_list())
        null_max_post.append(float(sample.loc[sample.after_change, "projector_distance"].max()))
    threshold = float(np.quantile(records, cfg.calibration_quantile))
    familywise = float(np.quantile(null_max_post, cfg.calibration_quantile))
    return threshold, familywise, len(records)


def evaluate_simulation(cfg: SimulationConfig) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    threshold, familywise_threshold, n_calibration_decisions = calibrate_simulation(cfg)
    records = []
    paths = []
    for scenario_index, scenario in enumerate(SCENARIOS):
        # Distinct seeds per scenario, disjoint from calibration seeds.
        for i in range(cfg.evaluation_paths):
            seed = cfg.seed_evaluation + 1000 * scenario_index + i
            grid = diagnostic_grid(generate_returns(seed, scenario, cfg), cfg)
            pre = grid.loc[~grid.after_change]
            post = grid.loc[grid.after_change]
            post_flags = post.loc[post.projector_distance > threshold]
            post_familywise_flags = post.loc[post.projector_distance > familywise_threshold]
            has_detection = bool(len(post_flags))
            delay = int(post_flags.n_past.iloc[0] - cfg.change_at) if has_detection else np.nan
            true_change = scenario in ("only-loading-change", "both")
            records.append({
                "scenario": scenario, "replicate": i, "seed": seed,
                "true_loading_change": true_change, "true_volatility_change": scenario in ("only-volatility-change", "both"),
                "n_pre_decisions": len(pre), "n_post_decisions": len(post),
                "pre_false_alarm_rate": float((pre.projector_distance > threshold).mean()),
                "post_trigger_rate": float((post.projector_distance > threshold).mean()),
                "post_ever_triggered": has_detection,
                "post_first_trigger_delay_trading_days": delay,
                "missed_loading_change": bool(true_change and not has_detection),
                "false_alarm_after_vol_only": bool(scenario == "only-volatility-change" and has_detection),
                "calibration_threshold": threshold,
                "exploratory_familywise_threshold": familywise_threshold,
                "exploratory_familywise_post_ever_triggered": bool(len(post_familywise_flags)),
                "exploratory_familywise_first_lag_days": (int(post_familywise_flags.n_past.iloc[0] - cfg.change_at) if len(post_familywise_flags) else np.nan),
            })
            for _, row in grid.iterrows():
                paths.append({"scenario": scenario, "replicate": i, "n_past": int(row.n_past),
                              "after_change": bool(row.after_change),
                              "projector_distance": float(row.projector_distance),
                              "flag": bool(row.projector_distance > threshold)})
    by_path = pd.DataFrame.from_records(records)
    summar = []
    for scenario, group in by_path.groupby("scenario", sort=False):
        pos = group[group.post_ever_triggered]
        is_change = bool(group.true_loading_change.iloc[0])
        summar.append({
            "scenario": scenario, "n_replicates": int(len(group)), "true_loading_change": is_change,
            "true_volatility_change": bool(group.true_volatility_change.iloc[0]),
            "pre_false_alarm_rate_per_decision": float(group.pre_false_alarm_rate.mean()),
            "post_trigger_rate_per_decision": float(group.post_trigger_rate.mean()),
            "post_ever_triggered_rate": float(group.post_ever_triggered.mean()),
            "detection_rate_given_loading_change": float(group.post_ever_triggered.mean()) if is_change else np.nan,
            "missed_detection_rate_given_loading_change": float(group.missed_loading_change.mean()) if is_change else np.nan,
            "false_alarm_rate_post_per_decision_no_loading_change": float(group.post_trigger_rate.mean()) if not is_change else np.nan,
            "false_alarm_any_post_no_loading_change": float(group.post_ever_triggered.mean()) if not is_change else np.nan,
            "median_detection_lag_days_if_triggered": float(pos.post_first_trigger_delay_trading_days.median()) if len(pos) and is_change else np.nan,
            "mean_detection_lag_days_if_triggered": float(pos.post_first_trigger_delay_trading_days.mean()) if len(pos) and is_change else np.nan,
            "simulated_threshold": threshold,
            "EXPLORATORY_familywise_threshold": familywise_threshold,
            "EXPLORATORY_familywise_post_any_rate": float(group.exploratory_familywise_post_ever_triggered.mean()),
            "EXPLORATORY_familywise_missed_change_rate": float(1.0-group.exploratory_familywise_post_ever_triggered.mean()) if is_change else np.nan,
            "EXPLORATORY_familywise_median_lag_days_if_detected": float(group.loc[group.exploratory_familywise_post_ever_triggered, "exploratory_familywise_first_lag_days"].median()) if is_change and group.exploratory_familywise_post_ever_triggered.any() else np.nan,
        })
    metadata = {
        "calibration_on_independent_null_paths": True,
        "calibration_seed_first": cfg.seed_calibration,
        "evaluation_seed_first": cfg.seed_evaluation,
        "threshold_quantile": cfg.calibration_quantile,
        "threshold": threshold,
        "EXPLORATORY_pathwise_max95_threshold": familywise_threshold,
        "EXPLORATORY_pathwise_method": "95th percentile of independent null maxima over 18 future decision looks; defined after observing high repeated-look false alarms; NOT pre-registered",
        "calibration_n_paths": cfg.calibration_paths,
        "calibration_n_decisions": n_calibration_decisions,
        "evaluation_n_paths_per_scenario": cfg.evaluation_paths,
        "change_at": cfg.change_at,
        "observation_days": cfg.days,
        "grid_step": cfg.grid_step,
        "no_statistical_p_values": True,
        "definition": "post flag any: at least one threshold exceedance among ALL 18 post-change decision dates; repeated looks inflate pathwise false alarms even if per-decision alarm ~0.05",
    }
    return pd.DataFrame.from_records(summar), by_path, metadata
