# Step 02 — PCA, factor-drift and classical risk baselines

**Purpose:** Executes original baseline, PCA, drift detection, simulation, historical comparisons, GMVP and robustness modules.

**What this step deliberately does not do:** No new factor definition and no refitting to improve retrospective scores.

**Entry point:** `run.py` (called by `python data/run_pipeline.py --source <FF25 ZIP>` from repository root).

**Main inputs:** Frozen FF25 source; verified output from prior step(s).

**Outputs:** `outputs/tables, outputs/figures, step02_factor_drift.json`. Large derived research files stay in the private run directory, never in the publishable source ZIP.

**How to understand the code:** Read the 5-line module docstring at the top of `run.py`, then follow the numbered comments. Read this step's `methods/` directory for the mathematical implementations and `settings/` for fixed parameters (when present). At execution, the one-command runner stages these exact source files in a private workspace with the module paths expected by the numerical code.
