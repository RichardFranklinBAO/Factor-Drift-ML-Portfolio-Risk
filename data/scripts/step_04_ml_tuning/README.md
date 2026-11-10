# Step 04 — Frozen ML hyperparameter grid

**Purpose:** Fits Ridge and RF/HistGB/XGBoost on past-only expanding training sets and 2012–2017 validation; checks original selected parameters.

**What this step deliberately does not do:** Never selects parameters with 2018–2025 outcomes; Mac XGB deviations are disclosed.

**Entry point:** `run.py` (called by `python data/run_pipeline.py --source <FF25 ZIP>` from repository root).

**Main inputs:** Frozen FF25 source; verified output from prior step(s).

**Outputs:** `step04_linear_models_validation.json, step04_tree_models_platform_comparison.json, private training outputs`. Large derived research files stay in the private run directory, never in the publishable source ZIP.

**How to understand the code:** Read the 5-line module docstring at the top of `run.py`, then follow the numbered comments. Read this step's `methods/` directory for the mathematical implementations and `settings/` for fixed parameters (when present). At execution, the one-command runner stages these exact source files in a private workspace with the module paths expected by the numerical code.
