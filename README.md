# When Is Factor Drift Informative?
### Machine Learning and Dynamic Factor Models for Portfolio Risk Forecasting

**Independent academic research project · Early-stage empirical finance study · Working paper (not peer reviewed)**

This independent academic research project studies whether PCA factor-space drift is informative for portfolio risk forecasting. It compares conventional volatility baselines and machine-learning models, reconstructs covariance matrices, and evaluates both full-matrix Gaussian risk scores and constrained minimum-variance portfolio outcomes. The contribution is an auditable comparison, including important negative results about unstable variance forecasts. This remains exploratory work; future research will add independent datasets, positive-by-construction risk models, model-refitted uncertainty analysis and more realistic portfolio constraints.

## Study and evidence

- **Data:** 25 Kenneth French size × book-to-market daily return portfolios (historical FF25 archive).
- **Model development:** 2000–2011; **validation:** 2012–2017; **retrospective evaluation:** 2018–2025.
- **Methods:** PCA, Ledoit–Wolf, HAR, Ridge, Random Forest, gradient boosting, XGBoost, Gaussian quasi-scoring, constrained GMVP, TreeSHAP and exploratory block bootstrap.
- **Interpretation:** Findings do not establish prospective superiority, causal shifts or investable alpha.

## Research paper

- [Working Paper (PDF)](paper/working_paper.pdf)
- [Supplementary Appendix (PDF)](paper/supplementary_appendix.pdf)
- [Editable manuscripts and graphics](paper/)

## Code layout and one-command run

The root folder is intentionally small. All runnable research code, model implementations, pinned parameters and necessary reference inputs live in [`data/scripts/`](data/scripts/), organized by eight research steps. This is a **single current research pipeline**, not a collection of historical release candidates. See the [research workflow guide](data/README.md) for the inputs and purpose of each stage.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r data/requirements.txt
python data/run_pipeline.py --plan
python data/run_pipeline.py \
  --source ~/Downloads/25_Portfolios_5x5_Daily_CSV.zip \
  --run-dir ~/Downloads/Factor_Drift_Scripts_Only_Run
```

**Required external data:** The archived FF25 CSV ZIP must have SHA256 `820936bd308756c3f66afbb211c9a2a929fed5f8fcf6253fc8a1dfbe2f7c7276`. The raw data are not included. A newer French Library download may not match the required historical vintage. Without the archived ZIP, cloning alone is insufficient to reproduce the empirical tables.

The pipeline stages numerical reference inputs in a private directory outside GitHub; necessary source identity and numerical integrity checks run automatically. It produces a paper evidence ZIP after completing all eight steps. Statistical inference is exploratory because the evaluation dates were already available during research development.

## Attribution and scope

The human author is responsible for interpretation, relevant third-party licenses, and applicable disclosure requirements. The paper has not undergone peer review. Do not redistribute the raw FF25 archive or private full-resolution forecast arrays from a local run.

## Limitations and future research

This is an **early-stage independent academic project**, not a finished or externally validated forecasting system. The current evidence is retrospective and mixed: more complex machine-learning models do not consistently outperform simpler risk benchmarks, and some variance predictions exhibit numerical instability. Several important extensions remain **future work, not completed results**:

- **Broader hyperparameter tuning:** Expand the deliberately limited search grids and test more systematic, time-ordered model selection and sensitivity analyses without using evaluation-period outcomes to choose parameters.
- **Additional modeling approaches:** Explore advanced time-series and probabilistic machine-learning methods, such as regularized temporal architectures and regime-aware forecasts, while retaining transparent linear and covariance benchmarks.
- **More robust risk estimates:** Compare positive-by-construction variance models, improved calibration, and safeguards against near-zero or nonpositive variance forecasts; examine how these choices affect covariance conditioning and downstream portfolio decisions.
- **Stronger validation and inference:** Evaluate genuinely independent asset universes or later, previously unexamined periods; investigate point-in-time data availability, model-refitted uncertainty estimates, and the impact of multiple model comparisons.
- **Greater economic realism:** Study alternative allocation constraints, estimation uncertainty, portfolio turnover, trading frictions, and sensitivity across market conditions.

These directions aim to make the research **more rigorous, robust, and economically informative**. They are not guarantees of better forecasting or investment performance: negative and inconclusive findings will remain part of the reported evidence.
