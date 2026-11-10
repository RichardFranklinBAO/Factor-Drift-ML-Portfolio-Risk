# Step 07 — TreeSHAP and anomaly explanation

**Purpose:** Refits 56 frozen model-year combinations, reconciles 16,800 FORECAST forecasts, explains RF/XGB, and handles HistGB separately.

**What this step deliberately does not do:** HistGB is NOT SHAP; SHAP is not causal; preserves actual Mac event months and float32 tolerance caveat.

**Entry point:** `run.py` (called by `python data/run_pipeline.py --source <FF25 ZIP>` from repository root).

**Main inputs:** Frozen FF25 source; verified output from prior step(s).

**Outputs:** `step07_explainability_evidence.zip and step07_explainability.json`. Large derived research files stay in the private run directory, never in the publishable source ZIP.

**How to understand the code:** Read the 5-line module docstring at the top of `run.py`, then follow the numbered comments. Read this step's `methods/` directory for the mathematical implementations and `settings/` for fixed parameters (when present). At execution, the one-command runner stages these exact source files in a private workspace with the module paths expected by the numerical code.
