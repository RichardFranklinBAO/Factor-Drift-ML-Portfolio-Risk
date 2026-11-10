# Step 07: Explain model predictions

**What this step does:** Reconstruct fitted predictions and summarize TreeSHAP, sensitivities and unstable variance cases.

**Input:** Fitted models, risk scores and flagged forecast cases.

**Output:** Feature attributions and risk-event explanations.

## Reading the code

1. Start with [`run.py`](run.py) for the sequence of operations.
2. See `methods/` for the mathematical implementations and `settings/` for fixed model parameters, where available.
3. `internal/` contains supporting checks and reference records. It is not a separate experiment.

**How to run:** Use the single project-level `python data/run_pipeline.py --source PATH_TO_FF25_ZIP`. You do not need to run individual files or internal checks manually.
