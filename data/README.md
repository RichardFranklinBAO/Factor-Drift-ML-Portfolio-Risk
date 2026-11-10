# Research pipeline: eight understandable steps

The project has one user-facing execution command: `python data/run_pipeline.py --source PATH_TO_FF25_ZIP`.
Each `step_XX_*` folder has a short README and a `run.py` entry point.

| Step | Purpose |
| --- | --- |
| 01 | Load and describe official daily portfolio returns |
| 02 | Estimate PCA factor structure and covariance benchmarks |
| 03 | Build lagged features and next-month risk labels without look-ahead |
| 04 | Select linear/tree parameters using historical validation |
| 05 | Produce fixed-parameter monthly risk and covariance forecasts |
| 06 | Compare forecast loss and constrained portfolio risk |
| 07 | Explain model predictions and unusual risk estimates |
| 08 | Export charts, tables and paper-ready evidence |

**Why is there an `internal/` folder?**
 It contains small reference files and mathematical consistency checks required to prevent silently incorrect outputs (wrong data vintage, future data leakage, invalid covariance estimates). These are automatically handled by the step runner, not instructions for readers to execute more code. The archive intentionally does **not** include an external test suite or a collection of old versions.

## Reproduce on macOS (Python 3.13)

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r data/requirements.txt
python data/run_pipeline.py --plan
python data/run_pipeline.py \
  --source ~/Downloads/25_Portfolios_5x5_Daily_CSV.zip \
  --run-dir ~/Downloads/Factor_Drift_Readable_Run
```

The specific Kenneth French FF25 archive, SHA256 `820936bd308756c3f66afbb211c9a2a929fed5f8fcf6253fc8a1dfbe2f7c7276`, is required but is not redistributed. You can supply the same archived ZIP used in the research; a different public-data vintage will fail deliberately. Large derived outputs stay outside the repository. Use the same command plus `--resume` to continue an interrupted run.

A completed run produces `pipeline_status.json` and `MAC_PAPER_RESULTS_AND_FIGURES_FOR_REVIEW.zip`. The study is retrospective and exploratory; passing integrity checks does not establish prospective forecasting superiority.

## Reading the implementation

Begin with each step's `README.md`, followed by its `run.py`. Mathematical implementations live in `methods/`, fixed settings in `settings/`, and validation helpers or reference records in `internal/`. The `internal/` directory is **not an extra pipeline stage** and should not be run manually. These checks help catch data-source mismatches, date leakage, and invalid covariance calculations.
