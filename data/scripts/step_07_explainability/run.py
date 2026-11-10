"""STEP 07 — Explain model forecasts and investigate anomalies.

Inputs: Historical forecasts, model settings, and risk evaluation results.
Process: Refit annual model states, compare forecasts, compute TreeSHAP and
         feature sensitivity, and explain high-loss observations.
Outputs: Explanatory tables and anomaly summaries.
Note: Feature attribution is descriptive, not causal."""
import sys
from scripts.pipeline.common import call, paths, report_status


def run(context):
    settings = paths(context)
    root = settings["workspace"]
    run_dir = settings["run_dir"]
    reports = settings["reports"]
    report = reports / "step07_explainability.json"
    log = reports / "step07_explainability.log"
    evidence = reports / "step07_explainability_evidence.zip"

    # The original EXPLAIN scientific models live in src/nonlinear/explainability/explain.py.
    # This script just prepares the verified Mac inputs and audit outputs.
    explainer = root / "scripts/step_07_explainability/explain_model_predictions.py"
    call([sys.executable, explainer, "--root", root,
          "--source", settings["source"],
          "--forecasting-report", reports / "step05_forecast_construction.json",
          "--risk_evaluation-evidence", reports / "step06_risk_evidence.zip",
          "--workdir", run_dir / "private/step07_explanations",
          "--report", report, "--log", log,
          "--evidence-zip", evidence], cwd=root)
    report_status(report, "PASS_EXPLAIN_MAC_EXPLAINABILITY_ONLY")


if __name__ == "__main__":
    run(sys.argv[1])
