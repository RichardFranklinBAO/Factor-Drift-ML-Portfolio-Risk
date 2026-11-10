# Step 06: Evaluate risk and portfolios

**What this step does:** Compute Gaussian scores, evaluate constrained minimum-variance portfolios and quantify uncertainty.

**Input:** Forecast covariance matrices and realized returns.

**Output:** 14-model scores, GMVP statistics, exploratory intervals and loss decompositions.

## Reading the code

1. Start with [`run.py`](run.py) for the sequence of operations.
2. See `methods/` for the mathematical implementations and `settings/` for fixed model parameters, where available.
3. `internal/` contains supporting checks and reference records. It is not a separate experiment.

**How to run:** Use the single project-level `python data/run_pipeline.py --source PATH_TO_FF25_ZIP`. You do not need to run individual files or internal checks manually.
