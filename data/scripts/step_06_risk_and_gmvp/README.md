# Step 06 — Gaussian scoring, constrained GMVP, uncertainty

**Purpose:** Scores 14 covariance models, 12 marginal models, GMVP portfolios, bootstrap comparisons and observed floor events.

**What this step deliberately does not do:** No ML re-training or censoring of failure months.

**Entry point:** `run.py` (called by `python data/run_pipeline.py --source <FF25 ZIP>` from repository root).

**Main inputs:** Frozen FF25 source; verified output from prior step(s).

**Outputs:** `step06_risk_evidence.zip and step06_risk_scoring.json`. Large derived research files stay in the private run directory, never in the publishable source ZIP.

**How to understand the code:** Read the 5-line module docstring at the top of `run.py`, then follow the numbered comments. Read this step's `methods/` directory for the mathematical implementations and `settings/` for fixed parameters (when present). At execution, the one-command runner stages these exact source files in a private workspace with the module paths expected by the numerical code.
