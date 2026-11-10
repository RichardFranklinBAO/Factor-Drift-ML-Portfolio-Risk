# Step 05: Forecast monthly asset risk

**What this step does:** Apply fixed model choices with yearly expanding-window refits to forecast 2018–2025 portfolio risks.

**Input:** Historical predictors and selected models.

**Output:** 12 marginal prediction sets and full forecast covariance matrices.

## Reading the code

1. Start with [`run.py`](run.py) for the sequence of operations.
2. See `methods/` for the mathematical implementations and `settings/` for fixed model parameters, where available.
3. `internal/` contains supporting checks and reference records. It is not a separate experiment.

**How to run:** Use the single project-level `python data/run_pipeline.py --source PATH_TO_FF25_ZIP`. You do not need to run individual files or internal checks manually.
