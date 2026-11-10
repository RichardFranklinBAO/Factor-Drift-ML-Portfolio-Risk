"""STEP 03 — Build time-ordered risk forecasting features.

Inputs: Historical returns and factor-drift indicators.
Process: Calculate rolling squared-return features, EWMA, downside measures,
         historical return features, and next-month risk targets.
Outputs: A/B feature panels and a data consistency report.
Note: No future-month returns are used as predictive features."""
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
    audit_program = root / "scripts/step_03_feature_engineering/internal/check_feature_source.py"
    call([sys.executable, audit_program, "--root", root,
          "--source", source_zip, "--out", audit_report], cwd=root)
    report_status(audit_report, "PASS_SOURCE_REBUILD_NUMERIC_ONLY")


if __name__ == "__main__":
    run(sys.argv[1])
