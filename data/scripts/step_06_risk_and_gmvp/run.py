"""STEP 06 — Evaluate forecast risk and portfolio economic performance.

Input:  Step 05 Mac-native covariance forecasts and historical realized returns.
Process: Evaluate 14-model Gaussian covariance loss, marginal-variance scores,
         constrained GMVP risk/turnover, exploratory bootstrap, and audit raw
         non-positive variance forecasts (never erase failed cases).
Output:  Private RISK score tables, integrity checks and evidence ZIP.
Note:    Does NOT re-train ML models or alter frozen prediction floors.
"""
import sys
from scripts.pipeline.common import call, paths, report_status


def run(context):
    settings = paths(context)
    root = settings["workspace"]
    run_dir = settings["run_dir"]
    reports = settings["reports"]
    report = reports / "step06_risk_scoring.json"
    log = reports / "step06_risk_scoring.log"
    evidence = reports / "step06_risk_evidence.zip"

    scorer = root / "scripts/step_06_risk_and_gmvp/score_and_audit.py"
    call([sys.executable, scorer, "--root", root,
          "--source", settings["source"],
          "--forecasting-report", reports / "step05_forecast_construction.json",
          "--workdir", run_dir / "private/step06_risk",
          "--report", report, "--log", log,
          "--evidence-zip", evidence], cwd=root)
    report_status(report, "PASS_RISK_MAC_SCORING_AND_QA_ONLY")


if __name__ == "__main__":
    run(sys.argv[1])
