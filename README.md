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

I designed, implemented, and reviewed an **eight-step research workflow** that connects financial questions with statistical modeling, reproducible computation, and economic evaluation. The project demonstrates the following research activities:

| Research activity | Methods and implementation |
|---|---|
| Research design | Formulated comparisons between short- and long-window PCA factor spaces, drift-triggered updates, and drift features in forecasting models |
| Data preparation | Parsed historical FF25 daily returns, checked data integrity and temporal availability, and reported descriptive risk statistics |
| Statistical modeling | Estimated PCA and Ledoit–Wolf covariance benchmarks, factor-drift metrics, HAR-style regression, and Ridge baselines |
| Machine learning | Built lagged risk features; compared Random Forest, HistGradientBoosting, and XGBoost; selected hyperparameters using 2012–2017 validation observations |
| Financial evaluation | Constructed positive-diagonal covariance forecasts with a common historical correlation estimator; evaluated 25-dimensional Gaussian scores and constrained minimum-variance portfolios |
| Research diagnosis | Investigated nonpositive raw variance forecasts, numerical conditioning, model robustness, exploratory bootstrap intervals, TreeSHAP, and feature sensitivity |
| Reproducibility | Organized a one-command Python pipeline with stage-level documentation, deterministic settings, automated integrity checks, and paper-ready tables/figures |

### Code, paper, and reproduction

The [Working Paper](paper/working_paper.pdf) and [Supplementary Appendix](paper/supplementary_appendix.pdf) explain the methodology and report results. The computational work is organized in [`data/scripts/`](data/scripts/) as eight numbered research steps. Each step has a short README and a readable `run.py`; core implementations live in `methods/`, while essential supporting checks are grouped in `internal/`. Start with the [pipeline guide](data/README.md).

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

The retrospective 2018–2025 evaluation covers **96 months and 2,011 trading days**. Among 14 covariance-forecasting methods, HAR-style models have the lowest observed average daily 25-dimensional Gaussian quasi-score (about **−242.147**), while the simple covariance baselines remain competitive. The binary PCA drift-update rule does not consistently outperform strong benchmarks.

A key negative finding is a model-reliability failure: **seven nonpositive raw marginal-variance predictions**—three from Ridge-FullA in June 2020 and four from XGB-A across October 2022 and April 2023—are mapped to a pre-specified small positive floor. Their resulting near-singular covariance directions lead to extreme Gaussian penalties, even though the realized volatility of constrained minimum-variance portfolios changes far less dramatically. This illustrates why marginal prediction fit, full covariance quality, and portfolio performance are distinct objectives.

These results are **descriptive and exploratory**, not evidence of prospective superiority, a causal economic regime shift, or implementable trading alpha. [Figures and summary tables](paper/) accompany the full paper.

## 4. Limitations and Future Directions

The project is **still at an early stage**. Several improvements could strengthen its scientific credibility and practical usefulness; none of the following extensions has been completed or established as superior:

- **More systematic tuning:** Current hyperparameter grids are intentionally modest. Future work could examine broader and more structured search spaces using strictly time-ordered validation, without optimizing on the retrospective evaluation outcomes.
- **Additional modeling approaches:** Compare more sophisticated probabilistic, regime-aware, and temporal machine-learning methods against transparent linear and covariance baselines, rather than assuming model complexity will help.
- **Positive-by-construction risk forecasts:** Investigate log-variance or other nonnegative parameterizations, covariance conditioning and calibration, and how rare forecast failures propagate into multivariate risk scores and allocations.
- **Stronger external validity:** Test genuinely new periods or independent asset universes and, where possible, point-in-time data vintages. The current 2018–2025 results were accessible during research development and are not an untouched prospective holdout.
- **More rigorous uncertainty and economic realism:** Extend model-refitted inference, sensitivity to multiple comparisons, realistic transaction costs, portfolio constraints, and robustness across market conditions.

The aim is to produce **more rigorous and robust evidence**, not to guarantee better performance or hide negative findings. The study uses constructed research portfolios, not directly executable security-level positions; interpretability is descriptive rather than causal. The author is responsible for the research claims, third-party data rights, and any required disclosure of AI-assisted research and writing.
