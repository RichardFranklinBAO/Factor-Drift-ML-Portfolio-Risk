"""STEP 06 — Evaluate forecast accuracy and portfolio outcomes.

Inputs: Predicted covariance matrices and realized FF25 returns.
Process: Score marginal and multivariate risk, calculate constrained
         minimum-variance portfolios, and summarize bootstrap uncertainty.
Outputs: Model comparisons, portfolio statistics, and numerical diagnostics.
Note: Retain and report nonpositive raw variance forecasts."""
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

    scorer = root / "scripts/step_06_risk_and_gmvp/evaluate_risk_and_portfolios.py"
    call([sys.executable, scorer, "--root", root,
          "--source", settings["source"],
          "--forecasting-report", reports / "step05_forecast_construction.json",
          "--workdir", run_dir / "private/step06_risk",
          "--report", report, "--log", log,
          "--evidence-zip", evidence], cwd=root)
    report_status(report, "PASS_RISK_MAC_SCORING_AND_QA_ONLY")


if __name__ == "__main__":
    run(sys.argv[1])
