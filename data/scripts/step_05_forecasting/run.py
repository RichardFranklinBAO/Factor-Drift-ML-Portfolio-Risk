"""STEP 05 — Construct monthly out-of-sample covariance forecasts.

Inputs: Historical A/B features and selected model settings.
Process: Refit models annually using earlier labels, forecast monthly marginal
         second moments, and combine them with historical correlations.
Outputs: 2018–2025 forecasts and covariance matrices."""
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
