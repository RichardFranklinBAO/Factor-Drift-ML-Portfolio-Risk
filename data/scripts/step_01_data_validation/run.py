"""STEP 01 — Data loading, integrity checks and descriptive quality audit.

Input:  Frozen Kenneth French daily FF25 ZIP (percent returns).
Process: Check source identity, Python packages, 69 tracked research files,
         parse percent -> decimal returns and report descriptive statistics.
Output:  reports/step01_data_validation.json, step01_data_profile.json,
         step01_data_quality_by_portfolio.csv, step01_data_quality_by_period.csv.
Safety:  NO deletion of extreme returns, imputation, winsorization, or scaling.
"""
from __future__ import annotations

import json
import platform
import sys

from scripts.pipeline.common import (
    EXPECTED_SOURCE, call, digest, need, paths, write
)
from scripts.step_01_data_validation.profile_data import write_profile


def check_research_code(root):
    """Confirm that no mathematical/model implementation changed in source."""
    hash_file = root / "public_release/research_code_hashes.json"
    frozen_hashes = json.loads(hash_file.read_text(encoding="utf-8"))
    mismatches = [
        name for name, expected_sha in frozen_hashes.items()
        if not (root / name).is_file() or digest(root / name) != expected_sha
    ]
    need(len(frozen_hashes) == 69 and not mismatches,
         f"Research method/source integrity failed: {mismatches[:5]}")


def check_python_environment():
    """Pin the versions used when comparing Mac and historical results."""
    need(platform.python_version_tuple()[:2] == ("3", "13"), "Python 3.13 required")
    import numpy
    import pandas
    import scipy
    import sklearn
    import xgboost
    import shap
    import numba

    versions = {
        "python": platform.python_version(), "numpy": numpy.__version__,
        "pandas": pandas.__version__, "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__, "xgboost": xgboost.__version__,
        "shap": shap.__version__, "numba": numba.__version__,
    }
    expected = {"numpy": "2.3.5", "pandas": "2.2.3",
                "scikit_learn": "1.8.0", "xgboost": "3.1.3"}
    need(all(versions[name] == value for name, value in expected.items()),
         f"Unexpected modeling dependency versions: {versions}")
    return versions


def run(context):
    settings = paths(context)
    root = settings["workspace"]
    source = settings["source"]
    reports = settings["reports"]

    # 1. Never accidentally analyze a different source vintage.
    need(source.is_file() and digest(source) == EXPECTED_SOURCE,
         "Source ZIP missing or SHA256 does not match frozen dataset")
    check_research_code(root)
    versions = check_python_environment()

    # 2. Call the existing, frozen scientific source/data safety gates.
    call([sys.executable, "-m", "public_release.source_check", source], cwd=root)
    call([sys.executable, "-m", "public_release.preflight", "--source", source], cwd=root)

    # 3. Describe the data, but do not change any values used downstream.
    quality = write_profile(source, reports)
    need(quality["source_zip_sha256"] == EXPECTED_SOURCE, "QA source changed")
    write(reports / "step01_data_validation.json", {
        "status": "PASS", "source_sha256": EXPECTED_SOURCE,
        "scientific_source_hash_checks": len(json.loads((root / "public_release/research_code_hashes.json").read_text())),
        "versions": versions, "historical_portfolios": 25,
        "historical_last_day": quality["last_included_date"],
        "data_quality_report": "step01_data_profile.json",
        "2026_outcomes_evaluated": False,
    })
    print("STEP 01 PASS — source verified, 25 portfolios profiled; no data altered.")


if __name__ == "__main__":
    run(sys.argv[1])
