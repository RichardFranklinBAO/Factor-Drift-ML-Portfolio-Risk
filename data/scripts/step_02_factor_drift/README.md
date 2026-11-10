# Step 02: Estimate factor structure

**What this step does:** Fit covariance benchmarks, estimate short/long PCA spaces, analyze drift decisions and portfolio implications.

**Input:** Verified historical returns.

**Output:** Covariance comparisons, drift indicators and baseline figures.

## Reading the code

1. Start with [`run.py`](run.py) for the sequence of operations.
2. See `methods/` for the mathematical implementations and `settings/` for fixed model parameters, where available.
3. `internal/` contains supporting checks and reference records. It is not a separate experiment.

**How to run:** Use the single project-level `python data/run_pipeline.py --source PATH_TO_FF25_ZIP`. You do not need to run individual files or internal checks manually.
