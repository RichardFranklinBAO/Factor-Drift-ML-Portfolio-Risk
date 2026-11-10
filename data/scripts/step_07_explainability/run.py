"""STEP 07 — Explain Mac-native predictions and examine failure months.

Input:  Audited FORECAST forecasts + RISK Gaussian/GMVP accounting evidence.
Process: Refit 56 frozen model/year fits, reconcile FORECAST predictions, compute
         TreeSHAP for RF/XGBoost and non-SHAP HistGB sensitivity. Audit every
         actually observed negative-variance month, including 2022-10.
Output:  Private explanation tables and EXPLAIN scientific evidence ZIP.
Safety:  Explanation only: no model re-tuning and no claim of SHAP causality.
"""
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
    explainer = root / "scripts/step_07_explainability/explain_and_audit.py"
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
