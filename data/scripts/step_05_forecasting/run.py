"""STEP 05 — Forecast future portfolio variance with frozen ML parameters.

Input:  FEATURE features and Step 04 selected model parameters; no test scores.
Process: Refit models annually with labels available at the as-of date,
         generate 2018–2025 monthly variance predictions, construct 25x25
         covariance matrices from the specified historical correlation estimator.
Output:  Private forecast CSV/NPY files and independent numeric QA report.
Safety:  No post-hoc tuning using 2018–2025 realized performance.
"""
import sys
from scripts.pipeline.common import call, paths, report_status


def next_unused_directory(path):
    """Preserve files from a previous failed attempt rather than deleting them."""
    if not path.exists():
        return path
    for number in range(2, 100):
        candidate = path.with_name(f"{path.name}_attempt_{number:02d}")
        if not candidate.exists():
            return candidate
    raise RuntimeError("Too many previous FORECAST attempts")


def run(context):
    settings = paths(context)
    root = settings["workspace"]
    run_dir = settings["run_dir"]
    reports = settings["reports"]
    report = reports / "step05_forecast_construction.json"
    log = reports / "step05_forecasts.log"
    work = next_unused_directory(run_dir / "private/step05_forecasts")

    call([sys.executable, root / "scripts/step_05_forecasting/build_2018_2025_forecasts.py",
          "--root", root, "--source", settings["source"],
          "--feature-audit", reports / "step03_feature_source_audit.json",
          "--linear_models-gate", reports / "step04_linear_models_validation.json",
          "--tree_models-report", reports / "step04_tree_models_platform_comparison.json",
          "--private-linear_models4", run_dir / "private/step04_linear_models_tree_models_predictions.zip",
          "--workdir", work, "--report", report, "--log", log], cwd=root)
    report_status(report, "PASS_FORECAST_MAC_CONSTRUCTION_ONLY")


if __name__ == "__main__":
    run(sys.argv[1])
