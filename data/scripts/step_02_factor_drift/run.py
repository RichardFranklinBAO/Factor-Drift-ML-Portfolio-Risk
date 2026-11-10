"""STEP 02 — Traditional covariance/PCA models and factor-drift study.

Input:  Verified FF25 ZIP from Step 01.
Process: Run the original baseline models, drift alerts, simulations, rolling
         historical validations, economics and robustness analyses.
Output:  Fresh baseline tables and figures under workspace/outputs/ plus QA JSON.
Note:    These are original frozen research modules, NOT new model definitions.
"""
from __future__ import annotations

import sys
import time

from scripts.pipeline.common import call, digest, need, paths, write

# Each tuple names one original research command and its purpose. The sequence
# matches the previously validated computation; changing order may change output.
RESEARCH_COMMANDS = [
    ("baseline_factor_models", ["-m", "scripts.step_02_factor_drift.baselines.run", "--zip", "{source}"]),
    ("drift_detection", ["-m", "scripts.step_02_factor_drift.drift_detection.compute", "--zip", "{source}"]),
    ("drift_report", ["-m", "scripts.step_02_factor_drift.drift_detection.report"]),
    ("historical_validation", ["-m", "scripts.step_02_factor_drift.validation.compute", "--zip", "{source}"]),
    ("baseline_report", ["-m", "scripts.step_02_factor_drift.validation.report"]),
    ("portfolio_economics", ["-m", "scripts.step_02_factor_drift.portfolio_economics.compute", "--zip", "{source}"]),
    ("synthetic_integrity", ["-m", "scripts.step_02_factor_drift.simulation.smoke"]),
    ("alert_diagnostics", ["-m", "scripts.step_02_factor_drift.drift_detection.audit_alert_failure", "--zip", "{source}"]),
    ("economic_value", ["-m", "scripts.step_02_factor_drift.portfolio_economics.audit_economic_value", "--zip", "{source}"]),
    ("robustness", ["-m", "scripts.step_02_factor_drift.validation.audit_robustness", "--zip", "{source}"]),
    ("literature_matrix", ["-m", "scripts.step_02_factor_drift.literature.build_matrix"]),
]


def run(context):
    settings = paths(context)
    root, source, reports = (settings[key] for key in ("workspace", "source", "reports"))
    start_ns = time.time_ns()
    finished = []

    # Run original code in its original order. Capture each module name in audit.
    for task_name, arguments in RESEARCH_COMMANDS:
        print("STEP 02:", task_name, flush=True)
        resolved = [str(source) if argument == "{source}" else argument
                    for argument in arguments]
        call([sys.executable, *resolved], cwd=root)
        finished.append(task_name)

    # Confirm required scientific outputs were actually generated.
    need((root / "outputs/tables/factor_drift_monthly.csv").is_file(),
         "Factor-drift monthly observations missing")
    for file_name in ("stage3_monthly_oos.csv", "stage3_oos_comparison.csv"):
        need((root / "outputs/tables" / file_name).is_file(), file_name + " missing")

    fresh_figures = {}
    figure_names = (
        "factor_drift_timeseries.png", "stage3_annual_gaussian_loss.png",
        "stage3_gated_vs_long_monthly.png", "stage4_gmvp_realized_volatility.png",
        "stage4_loss_difference_ci.png",
    )
    for figure_name in figure_names:
        figure = root / "outputs/figures" / figure_name
        if figure.is_file() and figure.stat().st_mtime_ns >= start_ns:
            fresh_figures[figure_name] = digest(figure)
    need("factor_drift_timeseries.png" in fresh_figures,
         "Expected newly rendered factor-drift chart, not bundled historical image")

    write(reports / "step02_factor_drift.json", {
        "status": "PASS", "original_modules_completed": finished,
        "freshly_generated_figures_sha256": fresh_figures,
        "historical_period": "2018-2025", "no_2026_outcomes": True,
    })


if __name__ == "__main__":
    run(sys.argv[1])
