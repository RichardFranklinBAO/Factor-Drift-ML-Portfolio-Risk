# Step 04: Choose ML parameters using historical validation

**What this step does:** Fit linear and tree models on 2012–2017 validation and keep parameter choices fixed for later forecasts.

**Input:** Monthly feature panel.

**Output:** Selected Ridge, RF, HistGB and XGBoost configurations.

## Reading the code

1. Start with [`run.py`](run.py) for the sequence of operations.
2. See `methods/` for the mathematical implementations and `settings/` for fixed model parameters, where available.
3. `internal/` contains supporting checks and reference records. It is not a separate experiment.

**How to run:** Use the single project-level `python data/run_pipeline.py --source PATH_TO_FF25_ZIP`. You do not need to run individual files or internal checks manually.
