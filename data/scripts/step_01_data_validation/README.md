# Step 01: Load and describe returns

**What this step does:** Verify the exact FF25 data archive, convert percent to decimal and summarize missingness, dispersion and extreme returns.

**Input:** FF25 daily archive.

**Output:** Data quality summaries and version consistency.

## Reading the code

1. Start with [`run.py`](run.py) for the sequence of operations.
2. See `methods/` for the mathematical implementations and `settings/` for fixed model parameters, where available.
3. `internal/` contains supporting checks and reference records. It is not a separate experiment.

**How to run:** Use the single project-level `python data/run_pipeline.py --source PATH_TO_FF25_ZIP`. You do not need to run individual files or internal checks manually.
