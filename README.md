# When Is Factor Drift Informative?
### Machine Learning and Dynamic Factor Models for Portfolio Risk Forecasting

**Independent academic research project · Early-stage empirical finance study · Working paper (not peer reviewed)**

## 1. What Is the Research Question?

**Can changes in estimated factor structure provide useful information for portfolio risk forecasting and risk-based investment decisions?** This is an independent, early-stage academic research project examining when PCA factor-space drift helps forecast future risk, whether nonlinear machine learning adds value beyond established methods, and how forecasting errors affect covariance matrices and minimum-variance portfolio decisions.

The study uses 25 Kenneth French size-by-book-to-market research portfolios. It connects **factor-drift diagnostics, next-month marginal risk prediction, full-covariance scoring, and portfolio evaluation**. The aim is to learn when more adaptive models help—and when complexity produces fragile forecasts. The findings are retrospective and exploratory, not peer reviewed or evidence of a tradable alpha strategy.

## 2. What I Did

I developed and executed an eight-step empirical research workflow spanning the research question, data processing, statistical modeling, machine learning, financial evaluation, interpretation, and reproducible reporting.

| Research activity | Work performed |
| --- | --- |
| Data preparation | Parsed FF25 daily returns, summarized data quality, and enforced chronological information cutoffs |
| Statistical analysis | Compared short- and long-history PCA, factor-space drift indicators, and covariance benchmarks including Ledoit–Wolf |
| Machine learning | Built lagged volatility and drift features; trained HAR/Ridge, Random Forest, HistGradientBoosting, and XGBoost; evaluated fixed hyperparameter grids on 2012–2017 validation data |
| Financial applications | Constructed covariance forecasts; compared 25-dimensional Gaussian loss and constrained global-minimum-variance portfolio outcomes |
| Interpretation | Investigated numerical forecast failures, performed exploratory block bootstrap comparisons, TreeSHAP, and feature-sensitivity analysis |
| Reproducible research | Organized a documented, one-command Python workflow producing paper-ready tables and figures |

The [Working Paper](paper/working_paper.pdf) and [Supplementary Appendix](paper/supplementary_appendix.pdf) describe the methods and results. The executable code is organized in eight steps under [data/scripts/](data/scripts/). Each step has a README and a `run.py`; mathematical implementations are in `methods/` and supporting numerical checks are under `internal/`.

**Run on a Mac with Python 3.13**, from the repository root:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r data/requirements.txt
python data/run_pipeline.py --plan
python data/run_pipeline.py \
  --source ~/Downloads/25_Portfolios_5x5_Daily_CSV.zip \
  --run-dir ~/Downloads/Factor_Drift_Research_Run
```

**Data prerequisite:** Full empirical reproduction requires the exact archived Kenneth French FF25 daily ZIP (SHA256: `820936bd308756c3f66afbb211c9a2a929fed5f8fcf6253fc8a1dfbe2f7c7276`). The raw archive and full-resolution derived forecasts are not redistributed. A later public data vintage may differ. See [the pipeline guide](data/README.md).

## 3. Project Results

The retrospective evaluation covers **2018–2025 (96 months; 2,011 trading days)** and compares **14 covariance forecasting methods**. HAR-style forecasts obtain the lowest observed mean daily 25-dimensional Gaussian quasi-score (about **−242.147**); the binary PCA drift-update rule does not consistently improve upon strong conventional benchmarks.

An informative adverse result is that **seven nonpositive raw marginal-variance predictions**—three Ridge-FullA events in June 2020 and four XGB-A events in October 2022 and April 2023—trigger the pre-specified small positive variance floor. The resulting extreme multivariate Gaussian penalties do not translate proportionally into realized volatility for constrained minimum-variance portfolios. This highlights the distinction between marginal prediction accuracy, full covariance reliability, and portfolio decisions.

The comparisons are descriptive; they do not demonstrate prospective superiority, causal factor breaks, or investable trading returns. The paper reports negative results rather than omitting them.

## 4. Limitations and Future Directions

**This project remains at an early stage.** The present results are mixed, and important improvements remain for future investigation—not accomplishments already demonstrated:

- **Broader hyperparameter search:** Test richer but strictly time-ordered tuning protocols without selecting models on the evaluation period.
- **Additional ML methods:** Explore probabilistic, temporal and regime-aware forecasting models while maintaining strong, interpretable baselines.
- **More robust risk forecasts:** Investigate positive-by-construction variance models, covariance conditioning, and sensitivity to near-zero risk predictions.
- **Independent evaluation:** Test additional asset universes, genuinely unexamined dates and, when possible, point-in-time data vintages.
- **Stronger inference and economic realism:** Consider model-refitted uncertainty, multiple-comparison adjustments, allocation constraints, turnover, and trading frictions.

These extensions aim to make the analysis **more rigorous, robust, and economically informative**. They do not guarantee better numerical results. The research uses constructed style portfolios, and the 2018–2025 period was available during study development. Interpretability results are descriptive, not causal. The author remains responsible for scientific interpretation, rights and appropriate disclosure of AI-assisted work.
