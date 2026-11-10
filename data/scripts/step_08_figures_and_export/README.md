# Step 08: Export reproducible research results

**What this step does:** Collect model tables, portfolio comparisons and figures into one research evidence package.

**Input:** Completed research stages.

**Output:** Paper-ready CSVs, plots and aggregate evidence ZIP.

## Reading the code

1. Start with [`run.py`](run.py) for the sequence of operations.
2. See `methods/` for the mathematical implementations and `settings/` for fixed model parameters, where available.
3. `internal/` contains supporting checks and reference records. It is not a separate experiment.

**How to run:** Use the single project-level `python data/run_pipeline.py --source PATH_TO_FF25_ZIP`. You do not need to run individual files or internal checks manually.
