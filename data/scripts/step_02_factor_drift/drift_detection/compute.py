"""Real FF25 drift diagnostics + independent known-DGP simulation. Stage 2 ONLY.

Run: python -m scripts.step_02_factor_drift.drift_detection.compute --zip /path/to/25_Portfolios_5x5_Daily_CSV.zip
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.data.load_french import parse_official_zip
from src.data.validate import audit_data, require_pass
from src.diagnostics.subspace import DriftConfig, monthly_diagnostics, frozen_threshold, annotate_flags
from src.diagnostics.simulation import SimulationConfig, evaluate_simulation
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]


def make_chart(frame: pd.DataFrame, thr: float, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = frame.copy()
    dates = pd.to_datetime(df.period + "-01")
    fig, axes = plt.subplots(3, 1, figsize=(13, 9.7), sharex=True, constrained_layout=True)
    axes[0].plot(dates, df.projector_distance, lw=1.2, label="Short vs long PCA projector distance")
    axes[0].axhline(thr, ls="--", lw=1.35, label="Frozen validation 95th percentile (not a p-value)")
    flagged = df.flag_high_distance
    axes[0].scatter(dates[flagged], df.loc[flagged, "projector_distance"], s=12, marker="o", label="Above threshold")
    axes[0].set_ylabel("Frobenius distance")
    axes[0].legend(loc="upper left", fontsize=9)
    axes[0].set_title("FF25 PCA subspace diagnostics — as-of prior month-end | k=5, 250 vs 1,500 days")

    axes[1].plot(dates, df.short_eigengap_ratio, label="250-day lambda5-lambda6 gap / lambda1", alpha=.85)
    axes[1].plot(dates, df.long_eigengap_ratio, label="1,500-day lambda5-lambda6 gap / lambda1", alpha=.85)
    axes[1].set_ylabel("Relative eigenvalue gap")
    axes[1].legend(loc="upper left", fontsize=9)
    axes[2].plot(dates, 100 * df.recent_ew_vol_annualized, label="60-day realized equal-weight basket volatility (annualized)")
    axes[2].set_ylabel("Realized vol (%)")
    axes[2].set_xlabel("Forecast month (diagnostic uses prior month-end only)")
    axes[2].legend(loc="upper left", fontsize=9)
    for ax in axes:
        ax.axvline(pd.Timestamp("2012-01-01"), color="0.55", ls=":", lw=.9)
        ax.axvline(pd.Timestamp("2018-01-01"), color="0.55", ls=":", lw=.9)
        ax.grid(alpha=.22)
    fig.savefig(path, dpi=175)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, type=Path, help="Provided original official French FF25 ZIP")
    ap.add_argument("--output", type=Path, default=ROOT / "outputs")
    ap.add_argument("--calibration-paths", type=int, default=160)
    ap.add_argument("--simulation-paths", type=int, default=80)
    args = ap.parse_args()
    frame, metadata = parse_official_zip(args.zip)
    qa = audit_data(frame, metadata, "2000-01-01", "2025-12-31")
    require_pass(qa)
    frozen = json.loads((ROOT / "outputs/reports/frozen_k.json").read_text())
    assert frozen["only_data_through"] == "2017-12-31"
    k = int(frozen["chosen_k"])
    cfg = DriftConfig(k=k)
    out = args.output
    for sub in ("tables", "reports", "figures"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    official = frame.loc["2000-01-01":"2025-12-31"].copy()
    with threadpool_limits(limits=1):
        series = monthly_diagnostics(official, cfg)
    threshold = frozen_threshold(series, cfg)
    diag = annotate_flags(series, threshold["distance_threshold"])
    diag.to_csv(out / "tables/factor_drift_monthly.csv", index=False)
    (out / "reports/frozen_drift_threshold.json").write_text(json.dumps(
        {**threshold, "zip_sha256": metadata["zip_sha256"],
         "status": "DESCRIPTIVE FLAG ONLY; no formal significance test"}, indent=2) + "\n")
    make_chart(diag, threshold["distance_threshold"], out / "figures/factor_drift_timeseries.png")

    phase = (diag.groupby("phase", sort=False)
             .agg(months=("period", "size"), flagged_months=("flag_high_distance", "sum"),
                  mean_distance=("projector_distance", "mean"),
                  median_distance=("projector_distance", "median"),
                  mean_short_gap=("short_eigengap_ratio", "mean"),
                  mean_long_gap=("long_eigengap_ratio", "mean"),
                  mean_recent_vol=("recent_ew_vol_annualized", "mean"))
             .reset_index())
    phase["flag_rate"] = phase.flagged_months / phase.months
    phase.to_csv(out / "tables/diagnostic_phases.csv", index=False)

    test = diag.loc[diag.phase == "test"]
    by_year = (test.groupby("year")
               .agg(months=("period", "size"), flagged_months=("flag_high_distance", "sum"),
                    mean_distance=("projector_distance", "mean"),
                    max_distance=("projector_distance", "max"),
                    mean_recent_vol=("recent_ew_vol_annualized", "mean"))
               .reset_index())
    by_year["flag_rate"] = by_year.flagged_months / by_year.months
    by_year.to_csv(out / "tables/diagnostic_by_year.csv", index=False)

    scfg = SimulationConfig(k=k, calibration_paths=args.calibration_paths,
                            evaluation_paths=args.simulation_paths)
    with threadpool_limits(limits=1):
        sim_summary, sim_paths, sim_meta = evaluate_simulation(scfg)
    sim_summary.to_csv(out / "tables/diagnostic_simulation.csv", index=False)
    sim_paths.to_csv(out / "tables/diagnostic_simulation_by_path.csv", index=False)
    (out / "reports/simulation_protocol.json").write_text(json.dumps(sim_meta, indent=2) + "\n")

    report = {
        "status": "STAGE2_EXECUTED",
        "official_data_sha256": metadata["zip_sha256"],
        "dataset": "25 value-weighted FF25 portfolios, 2000-01-03 to 2025-12-31",
        "factor_count_frozen_stage1": k,
        "diagnostic": "||P_250 - P_1500||_F, P = U @ U.T",
        "eigen_gap": "(lambda_k - lambda_(k+1)) / lambda_1, calculated separately on short and long PCA",
        "volatility": "past 60 daily equal-weight returns, standard deviation times sqrt(252)",
        "real_threshold": threshold,
        "diagnostics_first_month": str(diag.period.iloc[0]),
        "diagnostics_last_month": str(diag.period.iloc[-1]),
        "n_monthly_diagnostics": len(diag),
        "test_monthly_count": len(test),
        "test_months_flagged": int(test.flag_high_distance.sum()),
        "test_flag_rate": float(test.flag_high_distance.mean()),
        "test_max_distance_month": str(test.loc[test.projector_distance.idxmax(), "period"]),
        "test_max_distance": float(test.projector_distance.max()),
        "test_distance_vs_vol_pearson": float(test.projector_distance.corr(test.recent_ew_vol_annualized)),
        "simulated_threshold": sim_meta["threshold"],
        "simulation_results_file": "outputs/tables/diagnostic_simulation.csv",
        "does_not_claim": ["economic factor identification", "valid p-values", "Stage 3 OOS improvement", "simulation realism outside specified DGP"],
    }
    (out / "reports/stage2_machine_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print("STAGE 2: REAL FF25 (descriptive) + independent simulation")
    print(f"Real threshold (2012-17 95th empirical percentile): {threshold['distance_threshold']:.6f}")
    print("Phases:\n" + phase.to_string(index=False))
    print("Simulation:\n" + sim_summary.to_string(index=False))
    print("Completed outputs:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
