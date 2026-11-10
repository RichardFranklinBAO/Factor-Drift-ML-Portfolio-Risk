# Step 01 — Data integrity & descriptive QA

**Purpose:** Verifies raw source identity, 69 tracked research files and software versions. Parses percent-to-decimal returns. Produces per-portfolio daily standard deviations, annualized descriptive volatility, quantiles, missingness and extreme-return counts.

**What this step deliberately does not do:** No imputation, no winsorization, no removing 2020 crash days, and NO global z-score scaling.

**Entry point:** `run.py` (called by `python data/run_pipeline.py --source <FF25 ZIP>` from repository root).

**Main inputs:** Frozen FF25 source; verified output from prior step(s).

**Outputs:** `step01_data_validation.json, step01_data_profile.json, step01_data_quality_by_portfolio.csv, step01_data_quality_by_period.csv`. Large derived research files stay in the private run directory, never in the publishable source ZIP.

**How to understand the code:** Read the 5-line module docstring at the top of `run.py`, then follow the numbered comments. Read this step's `methods/` directory for the mathematical implementations and `settings/` for fixed parameters (when present). At execution, the one-command runner stages these exact source files in a private workspace with the module paths expected by the numerical code.
