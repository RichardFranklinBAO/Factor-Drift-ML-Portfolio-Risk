"""STEP 03 — Convert past returns into ML features and target variances.

Input:  Step 02 generated factor-drift indicators + frozen FF25 returns.
Process: Construct 20/60/250-day squared-return averages, EWMA, lagged monthly
         returns and PCA drift indicators. Respect all as-of dates.
Output:  7,800 portfolio-month observations, A/B features, source-based QA JSON.
Note:    The target is NEXT month's average squared daily return, not std dev.
"""
import sys
from scripts.pipeline.common import call, paths, report_status


def run(context):
    settings = paths(context)
    root = settings["workspace"]
    source_zip = settings["source"]
    audit_report = settings["reports"] / "step03_feature_source_audit.json"

    # First generate the panel using the unchanged scientific implementation.
    call([sys.executable, "-m", "src.nonlinear.build_panel", "--zip", source_zip], cwd=root)

    # Then independently recompute features from FF25 and confirm numeric agreement.
    audit_program = root / "scripts/step_03_feature_engineering/audit_independent_source.py"
    call([sys.executable, audit_program, "--root", root,
          "--source", source_zip, "--out", audit_report], cwd=root)
    report_status(audit_report, "PASS_SOURCE_REBUILD_NUMERIC_ONLY")


if __name__ == "__main__":
    run(sys.argv[1])
