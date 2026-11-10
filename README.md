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

This project is **still at an early stage**. While the current study establishes a reproducible empirical framework, several limitations provide opportunities for further investigation. The following extensions are proposed future work and have not yet been evaluated.

- **Broader Hyperparameter Tuning and Alternative Models:** The current study uses relatively small, predefined hyperparameter grids. Future work could investigate more systematic time-ordered model selection and additional probabilistic, temporal, or regime-aware machine-learning approaches, while maintaining strong statistical benchmarks.

- **Positive-by-Construction Risk Forecasting:** The observed negative raw risk predictions highlight the limitations of unconstrained regression models. Future research could investigate log-second-moment models, nonnegative parameterizations, improved calibration, and numerically stable covariance estimation.

- **More Robust Factor-Drift Detection:** The current PCA-based detector generates relatively few empirical alerts, and its simulation evidence is based partly on deliberately strong factor rotations. Future work could examine weaker or gradual structural changes, alternative detection thresholds, and repeated-monitoring error control.

- **Dynamic Covariance Modeling:** The current machine-learning framework predicts marginal risk measures and combines them with a common historical correlation estimate. An important extension is to investigate whether factor-drift information can improve dynamic correlation or full covariance forecasting.

- **Stronger Out-of-Sample Validation:** The 2018–2025 evaluation is retrospective rather than a genuinely untouched prospective holdout. Future research should evaluate predefined models on independent asset universes or previously unexamined periods, preferably using point-in-time data.

- **More Rigorous Inference and Economic Evaluation:** Future work could introduce model-refitted bootstrap inference, account for multiple model comparisons, and extend the existing portfolio analysis with more realistic trading frictions, alternative allocation constraints, and sensitivity across market conditions.

**The objective of these extensions is to develop more reliable, robust, and economically informative evidence—not simply to obtain better reported model performance.** The current findings remain exploratory, and future results may continue to favor simpler statistical models over more complex alternatives. third-party data rights, and any required disclosure of AI-assisted research and writing.
