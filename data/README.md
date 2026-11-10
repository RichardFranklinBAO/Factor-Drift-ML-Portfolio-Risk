# Reproduce the eight-step empirical study

**One entry point:** `run_pipeline.py` — all numerical research code and reference configurations live in the eight `scripts/step_*` folders. There is no independent test suite, legacy version, Docker image or global environment setup.

| Step | Purpose | Core source |
|---|---|---|
| 01 | Data loading, source identity and quality summaries | `scripts/step_01_data_validation/` |
| 02 | PCA factor drift, covariance baselines and simulation | `scripts/step_02_factor_drift/` |
| 03 | Leakage-safe monthly prediction features | `scripts/step_03_feature_engineering/` |
| 04 | Ridge, RF, HistGB and XGBoost validation and tuning | `scripts/step_04_ml_tuning/` |
| 05 | Historical expanding-window risk forecasts | `scripts/step_05_forecasting/` |
| 06 | Gaussian scores, minimum-variance portfolios and bootstrap | `scripts/step_06_risk_and_gmvp/` |
| 07 | Feature attribution and anomaly explanations | `scripts/step_07_explainability/` |
| 08 | Research tables, figures and evidence bundle | `scripts/step_08_figures_and_export/` |

Within each step, `methods/` contains the actual mathematical implementations, `settings/` the exact model parameters, and `reference_inputs/` only the small historical research inputs needed by the analysis. Code that checks data and numerical integrity is retained under Step 01's `integrity/`, rather than distributed as an additional release-testing product.

## Run on Mac (Python 3.13)

From repository root:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r data/requirements.txt
python data/run_pipeline.py --plan
python data/run_pipeline.py --source ~/Downloads/25_Portfolios_5x5_Daily_CSV.zip --run-dir ~/Downloads/Factor_Drift_Scripts_Only_Run
```

The **exact archived Kenneth French FF25 daily ZIP** is required: SHA256 `820936bd308756c3f66afbb211c9a2a929fed5f8fcf6253fc8a1dfbe2f7c7276`. The latest public source download may differ. The dataset is not redistributed.

The runner copies the step source into a private workspace and stages the original immutable mathematical code under its expected module paths **inside the private workspace only**. This avoids editing the verified algorithms to accommodate the prettier GitHub layout. Generated full-resolution FF25 outputs stay outside the repository.

If interrupted, run the same command with `--resume`; do not delete the private run directory. A complete run produces `pipeline_status.json` and `MAC_PAPER_RESULTS_AND_FIGURES_FOR_REVIEW.zip` in the run directory. Every stage's log is preserved there.

## Scope

The 2018–2025 study is retrospective and exploratory. The code does not prove an untouched prospective validation, market tradability, or the absence of numerical precision constraints.
