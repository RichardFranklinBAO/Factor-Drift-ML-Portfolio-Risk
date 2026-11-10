# Step 05 — Annual refits and covariance forecasts

**Purpose:** Uses frozen selected parameters for annual refits and monthly 2018–2025 variance predictions; builds past-only 25D covariance matrices.

**What this step deliberately does not do:** No validation/test re-tuning, no replacing negative predictions without an explicit floor audit.

**Entry point:** `run.py` (called by `python data/run_pipeline.py --source <FF25 ZIP>` from repository root).

**Main inputs:** Frozen FF25 source; verified output from prior step(s).

**Outputs:** `step05_forecast_construction.json, private 28,800-row forecast file and covariance arrays`. Large derived research files stay in the private run directory, never in the publishable source ZIP.

**How to understand the code:** Read the 5-line module docstring at the top of `run.py`, then follow the numbered comments. Read this step's `methods/` directory for the mathematical implementations and `settings/` for fixed parameters (when present). At execution, the one-command runner stages these exact source files in a private workspace with the module paths expected by the numerical code.
