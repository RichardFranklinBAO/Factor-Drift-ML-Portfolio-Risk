# Step 03: Build leakage-safe ML features

**What this step does:** Construct past-only rolling risk, downside, EWMA and factor-drift features; define next-month squared-return labels.

**Input:** Historical returns and past PCA diagnostics.

**Output:** Monthly feature panel, A/B variants and feature-source consistency.

## Reading the code

1. Start with [`run.py`](run.py) for the sequence of operations.
2. See `methods/` for the mathematical implementations and `settings/` for fixed model parameters, where available.
3. `internal/` contains supporting checks and reference records. It is not a separate experiment.

**How to run:** Use the single project-level `python data/run_pipeline.py --source PATH_TO_FF25_ZIP`. You do not need to run individual files or internal checks manually.
