# When Is Factor Drift Informative?
### Machine Learning and Dynamic Factor Models for Portfolio Risk Forecasting

**Independent academic research project · Early-stage empirical finance research · Working paper (not peer reviewed)**

## 1. What Is the Research Question?

**Can changes in financial factor structure improve future portfolio risk forecasts, and do these improvements translate into better portfolio allocation decisions?**

This is an **early-stage independent academic research project** investigating whether PCA-based factor drift provides additional information for financial risk prediction.

Using 25 size-by-book-to-market portfolios from the Kenneth French Data Library, the study examines three connected questions:

1. **Factor Structure:** Can differences between short-term and long-term PCA factor estimates help identify when risk models should adapt?
2. **Risk Forecasting:** Can traditional statistical models and machine-learning methods use factor-drift information to improve next-month risk forecasts?
3. **Portfolio Decisions:** How do differences in risk forecasts affect covariance estimation and the realized risk of minimum-variance portfolios?

The project connects statistical factor analysis, machine learning, and empirical portfolio risk management. It examines both successful and unsuccessful forecasting outcomes rather than assuming that more complex methods are necessarily better.

**The research is ongoing and exploratory.** The current findings provide a foundation for further methodological improvements, broader model tuning, stronger robustness checks, and independent validation.

## 2. What I Did

I designed, implemented, and reviewed an **eight-step empirical research workflow** connecting financial research questions with statistical modeling, machine learning, portfolio risk evaluation, and reproducible computation.

| Research Activity | Methods and Implementation |
|---|---|
| **Research Design** | Developed empirical comparisons of short- and long-window PCA factor structures, factor-drift-triggered model updates, and the incremental predictive value of drift-related features. |
| **Data Preparation** | Processed historical FF25 daily returns, assessed data quality, enforced past-only information cutoffs, and computed descriptive statistics including return volatility and distributional summaries. |
| **Statistical Modeling** | Implemented PCA-based factor and covariance estimators, Ledoit–Wolf covariance benchmarks, factor-drift diagnostics, HAR-style regressions, and Ridge models. |
| **Machine Learning** | Engineered lagged volatility, return, and factor-drift features; trained and compared Random Forest, HistGradientBoosting, and XGBoost models; selected hyperparameters using the 2012–2017 validation period. |
| **Financial Evaluation** | Constructed 25 × 25 risk matrices using predicted marginal second moments and historical Ledoit–Wolf correlations; evaluated multivariate Gaussian scores and constrained global minimum-variance portfolio outcomes. |
| **Research Diagnostics** | Investigated nonpositive variance forecasts and numerical instability; conducted exploratory block-bootstrap comparisons, TreeSHAP feature attribution, and model sensitivity analyses. |
| **Reproducibility** | Organized a one-command Python research pipeline with documented steps, fixed random seeds, software dependencies, automated source-integrity checks, and reproducible tables and figures. |

### Code, Paper, and Reproduction

The complete methodology and empirical findings are documented in the [Working Paper](paper/working_paper.pdf) and [Supplementary Appendix](paper/supplementary_appendix.pdf). The Python implementation is organized into eight research stages under [`data/scripts/`](data/scripts/), with mathematical methods, supporting checks, and a unified execution entry point.

Reproducing the reported empirical results requires the specified historical FF25 dataset and compatible software dependencies.

From the repository root on a Mac with Python 3.13:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r data/requirements.txt
python data/run_pipeline.py --plan
python data/run_pipeline.py \
  --source ~/Downloads/25_Portfolios_5x5_Daily_CSV.zip \
  --run-dir ~/Downloads/Factor_Drift_Research_Run
```

**Data prerequisite:** The research uses a specific archived Kenneth French FF25 daily CSV ZIP with SHA256 `820936bd308756c3f66afbb211c9a2a929fed5f8fcf6253fc8a1dfbe2f7c7276`. Raw data are not redistributed. A newer download may differ and therefore fail the source check. Full-resolution derived outputs are written outside the repository. The pipeline cannot reproduce the reported empirical tables without the matching input archive.

## 3. Project Results

**Factor-Drift Evaluation.** The PCA-based factor-drift analysis compared nine covariance estimators over 2018–2025. The drift-triggered model-switching rules did not consistently improve multivariate Gaussian risk scores relative to established benchmarks such as Ledoit–Wolf covariance estimation and long-history PCA with EWMA risk estimates.

**Risk Forecasting Performance.** In a separate evaluation of 14 covariance-forecasting methods across **96 months and 2,011 trading days**, HAR-OLS and HAR-Ridge achieved the lowest observed average daily 25-dimensional Gaussian quasi-score (approximately **−242.147**). More flexible machine-learning models did not consistently outperform simpler statistical benchmarks.

**Model Reliability and Portfolio Implications.** A notable finding was the occurrence of **seven negative raw marginal-risk predictions**: three from Ridge-FullA in June 2020, one from XGB-A in October 2022, and three from XGB-A in April 2023. These predictions were retained and mapped to a pre-specified positive variance floor of \(10^{-10}\). The resulting covariance forecasts produced extreme Gaussian scoring penalties. However, the realized volatility of constrained minimum-variance portfolios changed much less dramatically.

This highlights an important distinction between **marginal risk prediction, full covariance forecast quality, and portfolio-level outcomes**. Improvements or failures under one evaluation metric do not necessarily translate proportionately into another.

**Research Scope.** These findings are retrospective and exploratory. They do not establish prospective forecasting superiority, causal changes in economic factor structures, or implementable trading alpha. The complete results, figures, and robustness diagnostics are documented in the [Working Paper](paper/working_paper.pdf) and [Supplementary Appendix](paper/supplementary_appendix.pdf).

## 4. Limitations and Future Directions

The project is **still at an early stage**. Several improvements could strengthen its scientific credibility and practical usefulness; none of the following extensions has been completed or established as superior:

- **More systematic tuning:** Current hyperparameter grids are intentionally modest. Future work could examine broader and more structured search spaces using strictly time-ordered validation, without optimizing on the retrospective evaluation outcomes.
- **Additional modeling approaches:** Compare more sophisticated probabilistic, regime-aware, and temporal machine-learning methods against transparent linear and covariance baselines, rather than assuming model complexity will help.
- **Positive-by-construction risk forecasts:** Investigate log-variance or other nonnegative parameterizations, covariance conditioning and calibration, and how rare forecast failures propagate into multivariate risk scores and allocations.
- **Stronger external validity:** Test genuinely new periods or independent asset universes and, where possible, point-in-time data vintages. The current 2018–2025 results were accessible during research development and are not an untouched prospective holdout.
- **More rigorous uncertainty and economic realism:** Extend model-refitted inference, sensitivity to multiple comparisons, realistic transaction costs, portfolio constraints, and robustness across market conditions.

The aim is to produce **more rigorous and robust evidence**, not to guarantee better performance or hide negative findings. The study uses constructed research portfolios, not directly executable security-level positions; interpretability is descriptive rather than causal. The author is responsible for the research claims, third-party data rights, and any required disclosure of AI-assisted research and writing.
