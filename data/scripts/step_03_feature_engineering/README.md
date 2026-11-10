# Step 03 — Feature engineering and no-look-ahead audit

**Purpose:** Converts past FF25 daily returns to rolling squared returns, EWMA, downside and PCA-drift predictors; next-month squared returns form labels.

**What this step deliberately does not do:** Features are not arbitrary raw prices; target squared-return mean is not sample standard deviation.

**Entry point:** `run.py` (called by `python data/run_pipeline.py --source <FF25 ZIP>` from repository root).

**Main inputs:** Frozen FF25 source; verified output from prior step(s).

**Outputs:** `FEATURE_ML_PANEL.csv, FEATURE_FEATURES_A/B.csv, step03_feature_source_audit.json`. Large derived research files stay in the private run directory, never in the publishable source ZIP.

**How to understand the code:** Read the 5-line module docstring at the top of `run.py`, then follow the numbered comments. Read this step's `methods/` directory for the mathematical implementations and `settings/` for fixed parameters (when present). At execution, the one-command runner stages these exact source files in a private workspace with the module paths expected by the numerical code.
