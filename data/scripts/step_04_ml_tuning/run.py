"""STEP 04 — Validate and select machine-learning hyperparameters.

Input:  Step 03 portfolio-month panel and official source ZIP.
Process: Ridge/linear grid (LINEAR), then RF/HistGB/XGBoost A grid and B evaluation
         (TREE) using 2012–2017 validation only. Annual refits use past labels.
Output:  Selected parameters, candidate scores, private forecasts, deviation log.
Safety:  Same selected hyperparameters as frozen research; XGB Mac/Linux numeric
         differences are disclosed, not called an exact reproduction.
"""
from __future__ import annotations
import sys
from scripts.pipeline.common import call, need, paths, read, report_status, write


def run(context):
    settings = paths(context)
    root, run_dir, reports, source = (settings[name] for name in
                                    ("workspace", "run_dir", "reports", "source"))

    # A. Linear-model tuning: verify ten LINEAR candidates against historical scores.
    feature_audit = reports / "step03_feature_source_audit.json"
    linear_models_report = reports / "step04_linear_models_validation.json"
    call([sys.executable, root / "scripts/step_04_ml_tuning/audit_linear_validation.py",
          "--root", root, "--source", source, "--feature-audit", feature_audit,
          "--out", linear_models_report], cwd=root)
    report_status(linear_models_report, "PASS_LINEAR_MAC_NUMERIC_DIAGNOSTIC_ONLY")

    # B. Tree-model tuning: compare frozen parameter grid on Mac.
    tree_models_report = reports / "step04_tree_models_platform_comparison.json"
    tree_models_log = reports / "step04_tree_models_training.log"
    private_predictions = run_dir / "private/step04_linear_models_tree_models_predictions.zip"
    call([sys.executable, root / "scripts/step_04_ml_tuning/audit_nonlinear_validation.py",
          "--root", root, "--source", source,
          "--feature-audit", feature_audit, "--linear_models-gate", linear_models_report,
          "--out", tree_models_report, "--log", tree_models_log,
          "--save-private-results", private_predictions], cwd=root, allow_exit=(1,))
    outcome = read(tree_models_report)
    outcome_status = outcome.get("status")
    need(outcome_status in ("PASS_TREE_MAC_NUMERIC_DIAGNOSTIC_ONLY",
                            "REVISE_TREE_MAC_SCORE_DEVIATION"),
         f"TREE did not complete validation: {outcome_status} {outcome.get('error')}")

    # C. Never silently reselect parameters to improve retrospective test results.
    frozen_parameters = read(root / "configs/nonlinear/FORECAST_PROTOCOL_LOCK.json")[
        "TREE_selected_A_hyperparameters"]
    need(outcome.get("selected_hyperparameters") == frozen_parameters,
         "Mac selected hyperparameters differ from frozen research")
    summary = outcome.get("summary", {})
    need(summary.get("n_A_candidates") == 12 and summary.get("n_annual_fits") == 90,
         "Unexpected TREE candidate grid/annual fits")
    if outcome_status == "REVISE_TREE_MAC_SCORE_DEVIATION":
        differences = outcome.get("tree_models_score_deviations")
        need(differences and all(item.get("family") == "XGB" for item in differences),
             "Unexpected divergence beyond approved XGBoost platform differences")
        need(outcome.get("linear_models_score_max_error", {}).get("qlike_month_equal", {})
             .get("n_exceeding_tolerance") == 0, "LINEAR scores unexpectedly changed")
        print("TREE platform difference: XGBoost only; results flagged for paper.")
    need(private_predictions.is_file(), "Missing LINEAR/TREE private evidence")
    write(reports / "step04_tuning_decision.json", {
        "status": "PASS_WITH_DISCLOSED_PLATFORM_DIFFERENCE"
                  if outcome_status.startswith("REVISE") else "PASS",
        "tree_models_actual_status": outcome_status,
        "platform_deviations": outcome.get("tree_models_score_deviations", []),
        "selected_hyperparameters": frozen_parameters,
        "test_2018_2025_used_to_tune": False,
        "linear_models_tree_models_private_archive": str(private_predictions),
        "no_re_tuning_for_paper": True,
    })


if __name__ == "__main__":
    run(sys.argv[1])
