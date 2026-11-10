# Research pipeline — stage-by-stage guide

Run the research from the **repository root** with `python data/run_pipeline.py`. Everything required by the eight-stage Python code lives under `data/` (except the third-party raw FF25 archive, supplied separately).

| Stage | Research task | What it reads | What it produces |
|---|---|---|---|
| 01 | Data Loading & Quality Assessment | Verified FF25 return ZIP, archived modeling settings | Date/missingness checks, portfolio and period descriptive statistics |
| 02 | Factor Structure & Baselines | Historical returns, covariance/PCA settings | Subspace-drift diagnostics, benchmark risk matrices, alert analyses, synthetic scenarios |
| 03 | Feature Engineering | Lagged return history and factor diagnostics | Time-ordered 25-portfolio monthly predictor panel and leakage evidence |
| 04 | ML & Hyperparameter Tuning | 2012–2017 validation panel | Validation-selected Ridge/tree model settings and scoring audits |
| 05 | Forecasting | Chosen settings and pre-evaluation history | January expanding-window refits; 2018–2025 covariance predictions |
| 06 | Gaussian Risk & GMVP | Fresh forecasts and realized returns | Loss/portfolio comparisons, bootstrap summaries and floor audits |
| 07 | Explainability | Fitted model definitions and verified forecast histories | TreeSHAP, feature perturbations and anomaly explanations |
| 08 | Figures & Export | Completed risk and explainability evidence | CSV summaries, PNG figures, compact evidence ZIP |

**No interpolation, global standardization of all returns, trimming of crisis observations or re-tuning using test outcomes is introduced by the runner.** The standardization for regularized linear learners happens inside each training window as defined in the scientific code.

The one-command runner creates an independent private workspace outside the source repository. Use a new `--run-dir` for each full attempt and `--resume` only within the same code and data identity.

All current source files are located in `data/src`, `data/scripts`, `data/configs`; all curated model summaries are in `data/results`, baseline reference inputs remain in `data/outputs`, and the manuscript is in `data/paper`. Those reference inputs are part of the executable scientific protocol, not leftover draft versions.

**Input vintage requirement:** `820936bd308756c3f66afbb211c9a2a929fed5f8fcf6253fc8a1dfbe2f7c7276`.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r data/requirements.txt
python data/run_pipeline.py --source ~/Downloads/25_Portfolios_5x5_Daily_CSV.zip --run-dir ~/Downloads/Factor_Drift_Independent_Run
```
