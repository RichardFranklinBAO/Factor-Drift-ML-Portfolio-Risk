---
title: "Supplementary Appendix"
subtitle: "When Is Factor Drift Informative? Machine Learning and Dynamic Factor Models for Portfolio Risk Forecasting"
author: "Conglin Bao"
date: "November 2026"
---

*Supplementary appendix · November 2026 · Not peer reviewed. All tabulated results are from the same Apple Silicon research execution as the main paper. The 2018–2025 evaluation is retrospective and exploratory, not an untouched prospective holdout.*

# S1. Research design and data identity

The study contains a nine-model factor-drift/covariance comparison and a supervised marginal-risk forecasting analysis with a fixed training and validation protocol. Its 2000–2025 supervised panel contains 312 target calendar months and 7,800 portfolio-month rows; 1994–1999 serves only as historic warm-up. The 2018–2025 window contains 96 months and 2,011 evaluation trading days. The full latest-vintage French data archive SHA256 is `820936bd308756c3f66afbb211c9a2a929fed5f8fcf6253fc8a1dfbe2f7c7276`.

The input file is a retrospectively collected *research series*, not a record of the exact archived portfolio returns and public availability on each historical decision date. The 2018–2025 research outcomes were available during study development, so ML differences on this period are **retrospective exploratory** rather than prospective confirmations. No quarantined 2026 outcomes enter any table.

# S2. Factor-drift diagnostic and covariance baselines

## S2.1 Seven alert months

The diagnostic uses 250- versus 1,500-day $k=5$ projection matrices and the 2012–2017 95th-percentile cutoff. The alert-matched loss increments in this table are summed 25D Gaussian score differences versus the long-history PCA+EWMA model, not monetary P&L.

| Month | Decision date | Distance | Threshold margin | Gate − Long loss |
| :-- | --: | --: | --: | --: |
| 2018-09 | 2018-08-31 | 1.5418 | 0.0013 | -5.05 |
| 2020-03 | 2020-02-28 | 1.5450 | 0.0045 | 2,478.92 |
| 2023-07 | 2023-06-30 | 1.5527 | 0.0122 | 96.80 |
| 2023-08 | 2023-07-31 | 1.5569 | 0.0164 | 38.58 |
| 2023-09 | 2023-08-31 | 1.5578 | 0.0173 | -8.29 |
| 2025-01 | 2024-12-31 | 1.5580 | 0.0174 | -23.82 |
| 2025-02 | 2025-01-31 | 1.5586 | 0.0180 | 17.83 |

**Table S1.** Seven alert months, as-of dates, distances, threshold margin and subsequent 25D monthly loss increments. Source: independently regenerated factor-drift baseline results in the current pipeline. The net signed additional loss is +2,594.988, of which +2,478.922 occurred in March 2020 (95.5273% net signed share).

## S2.2 March 2020 decomposition

The forecast formed on February 28, 2020 is held fixed for March's 22 realized daily return vectors. The gate and nonlinear-model covariance forecasts are evaluated as distinct estimators.

| Covariance model | Logdet sum | Quadratic sum | Full score sum |
|:--|--:|--:|--:|
| GatedSwitch-EWMA40 | -6,327.511 | 9,907.976 | 3,580.465 |
| LH1500-EWMA40 | -6,293.371 | 7,394.915 | 1,101.544 |
| LedoitWolf-250 | -6,161.956 | 6,777.021 | 615.065 |
| Gated minus long | -34.140 | +2,513.062 | +2,478.922 |

The logdet and precision-weighted quadratic parts are algebraically additive. The large observed quadratic differential does not identify an underlying economic loading change, a macro shock or an economically interpretable principal component.


## S2.3 Simulation and repeated-monitoring risks

| Scenario | Paths | Per-decision alert | Any alert/path | Median lag (days) |
| :-- | --: | --: | --: | --: |
| neither | 80 | 5.56% | 28.75% | n/a |
| only-volatility-change | 80 | 0.07% | 1.25% | n/a |
| only-loading-change | 80 | 90.49% | 100.00% | 60 |
| both | 80 | 98.89% | 100.00% | 20 |

**Table S2.** Fixed-design stylized Monte Carlo evaluation, 80 independent paths per prescribed change mechanism. The strong factor rotations were deliberately imposed; no claim is made about detecting subtle or gradual economic loading breaks. Repeated monitoring raises pathwise alert probability relative to one-shot false alarm calibration.

# S3. Feature engineering, model specification and validation

## S3.1 Exact A/B features

Feature A is the exact ten-variable predictor set:

1. `own_sq_mean_20`, `own_sq_mean_60`, `own_sq_mean_250`;
2. `own_ewma_sq_hl40` and `own_downside_sq_mean_60`;
3. `own_prev_month_simple_return`;
4. `market_ew_sq_mean_20` and `market_ew_sq_mean_60`;
5. `size_bucket` and `bm_bucket`.

Feature B adds precisely `pca_projector_distance` and `pca_short_eigengap_ratio`. The two extra values are single market-month diagnostics repeated across all 25 portfolios.

Every fitted forecast uses a previously completed target-month label; models refit annually in January with a growing historical training sample. The linear models choose regularization from $\{0.1,1,10\}$, and the tree-model stage examines exactly four A-only candidates per nonlinear family and then holds parameters fixed when running B. All technical definitions are in `configs/nonlinear/LINEAR_MODEL_CONFIGS.json`, `configs/nonlinear/TREE_MODEL_PROTOCOL.json` and `configs/nonlinear/FORECAST_PROTOCOL_LOCK.json`.

## S3.2 Validation-selected nonlinear hyperparameters

| Learner | Selected settings | B ablation rules |
|:--|:--|:--|
| Random Forest | 300 trees; max depth 5; min leaf 25 | Same fitted family, dates and settings; add two diagnostics |
| HistGradientBoosting | 200 iterations; learning rate 0.05; max leaves 7; L2 0 | Same selected A parameters; no B-only tuning |
| XGBoost | 300 estimators; learning rate 0.05; depth 3; min child weight 50 | Same selected A parameters; no B-only tuning |

The 2012–2017 validation period selects model hyperparameters; the conventional EWMA40 benchmark has validation QLIKE -8.239997. The selected hyperparameters are held fixed for evaluation. These validation scores are not independent evidence of model-family superiority, and the 2018–2025 retrospective results should not be interpreted as prospective confirmation.

# S4. Marginal and multivariate risk model results

## S4.1 Marginal forecasts

| Model | Month-equal QLIKE ↓ | Variance MAE ↓ | Floors |
| --- | ---: | ---: | ---: |
| HAR_OLS | -7.401 | 0.000163002 | 0 |
| HAR_Ridge | -7.401 | 0.000163002 | 0 |
| RF-A | -7.383 | 0.000155275 | 0 |
| RF-B | -7.378 | 0.000161946 | 0 |
| XGB-B | -7.368 | 0.000159270 | 0 |
| HistGB-B | -7.343 | 0.000165363 | 0 |
| HistGB-A | -7.329 | 0.000173877 | 0 |
| Persistence | -7.308 | 0.000183617 | 0 |
| EWMA40 | -7.227 | 0.000166659 | 0 |
| Rolling250 | -7.112 | 0.000188604 | 0 |
| XGB-A | 1,865.891 | 0.000164429 | 4 |
| Ridge_FullA | 3,461.575 | 0.000170824 | 3 |

**Table S3.** Observed 2018–2025 month-equal marginal QLIKE. All fixed $10^{-10}$ floors are included; the seven observed events are listed in S5.

## S4.2 Full covariance forecasts

| Model | 25D Gaussian/day ↓ | Fixed EW/day ↓ |
| --- | ---: | ---: |
| HAR_OLS | -242.147 | -7.535 |
| HAR_Ridge | -242.147 | -7.535 |
| EWMA40 | -241.679 | -7.329 |
| LedoitWolf-250 | -241.278 | -7.218 |
| Rolling250 | -241.244 | -7.218 |
| RF-A | -239.915 | -7.530 |
| RF-B | -239.805 | -7.521 |
| LH1500-EWMA40 | -239.499 | -7.336 |
| XGB-B | -239.157 | -7.526 |
| HistGB-A | -239.096 | -7.478 |
| HistGB-B | -238.661 | -7.493 |
| Persistence | -237.657 | -7.466 |
| XGB-A | 370,736.339 | -7.516 |
| Ridge_FullA | 477,211.033 | -7.584 |

**Table S4.** Observed mean daily scores over 2,011 evaluated days and 96 months. Twelve hybrid methods use a shared historical-window Ledoit–Wolf correlation estimate; stand-alone LedoitWolf-250 and LH1500-EWMA40 are different covariance estimators.

# S5. Three observed floor-event case studies

## S5.1 Raw negative predictions and positive floor

The fitted regressions produced exactly seven raw nonpositive daily second-moment forecasts. All seven are mapped to the fixed variance floor $10^{-10}$ and retained in every scoring and diagnostic calculation: three Ridge-FullA cases in June 2020, one XGB-A case in October 2022 and three XGB-A cases in April 2023.

| Month | Model | Portfolio | Raw forecast | Applied floor | Observed daily second-moment proxy |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2020-06 | Ridge_FullA | ME4 BM1 | -3.57114e-05 | 1e-10 | 0.000287462 |
| 2020-06 | Ridge_FullA | BIG LoBM | -2.86806e-05 | 1e-10 | 0.000273722 |
| 2020-06 | Ridge_FullA | ME5 BM2 | -2.81955e-05 | 1e-10 | 0.000271373 |
| 2022-10 | XGB-A | ME5 BM2 | -3.56289e-05 | 1e-10 | 0.00023578 |
| 2023-04 | XGB-A | BIG LoBM | -1.49682e-05 | 1e-10 | 8.18253e-05 |
| 2023-04 | XGB-A | ME5 BM2 | -8.1645e-05 | 1e-10 | 6.22026e-05 |
| 2023-04 | XGB-A | ME5 BM3 | -4.70958e-05 | 1e-10 | 6.97753e-05 |

**Table S5.** Identified raw negative marginal predictions (squared-decimal daily return units), positive floor and subsequently observed second-moment target. The listed target is a retrospectively scored outcome, not a model input.

## S5.2 Multivariate precision-score accounting

| Method/month | Logdet | Quadratic | Gaussian total |
| --- | ---: | ---: | ---: |
| Ridge_FullA / 2020-06 | -6,451.0 | 960,150,350.0 | 960,143,899.0 |
| HAR_Ridge / 2020-06 | -5,168.2 | 258.5 | -4,909.7 |
| LedoitWolf-250 / 2020-06 | -5,305.6 | 332.3 | -4,973.3 |
| LH1500-EWMA40 / 2020-06 | -5,796.7 | 753.1 | -5,043.6 |
| XGB-A / 2022-10 | -5,875.2 | 469,308,950.5 | 469,303,075.3 |
| XGB-B / 2022-10 | -5,453.4 | 550.7 | -4,902.6 |
| LedoitWolf-250 / 2022-10 | -5,621.7 | 499.5 | -5,122.2 |
| LH1500-EWMA40 / 2022-10 | -5,690.4 | 632.8 | -5,057.6 |
| XGB-A / 2023-04 | -6,456.5 | 276,725,443.6 | 276,718,987.1 |
| XGB-B / 2023-04 | -5,199.7 | 506.6 | -4,693.0 |
| LedoitWolf-250 / 2023-04 | -5,067.1 | 322.7 | -4,744.4 |
| LH1500-EWMA40 / 2023-04 | -5,158.7 | 468.9 | -4,689.7 |

**Table S6.** Summed 25D Gaussian score components for all three flagged months and the documented comparison methods. Quadratic penalties dominate where near-zero forecast eigenvalues align with realized return directions; independent risk-evaluation/explanation-stage Cholesky reconciliations support these computations.

The 2020-06 Ridge-FullA floored assets received an aggregate **45%** of the affected model's monthly target GMVP weights; XGB-A's affected assets received **15%** in 2022-10 and **45%** in 2023-04. This describes constrained allocations over constructed style portfolios, not an implementable realized trading test. 

# S6. Observed 14-model GMVP comparisons and cost scenarios

| Method | Gross vol. % | Turnover % | CAGR 0 bps % | CAGR 10 bps % | CAGR 25 bps % |
| --- | ---: | ---: | ---: | ---: | ---: |
| Persistence | 19.27 | 373.7 | 13.11 | 12.27 | 11.02 |
| Rolling250 | 19.54 | 87.9 | 10.92 | 10.73 | 10.44 |
| EWMA40 | 19.24 | 143.9 | 12.35 | 12.02 | 11.54 |
| HAR_OLS | 19.29 | 256.4 | 13.26 | 12.68 | 11.82 |
| HAR_Ridge | 19.29 | 256.4 | 13.26 | 12.68 | 11.82 |
| Ridge_FullA | 19.53 | 376.7 | 13.69 | 12.84 | 11.57 |
| RF-A | 19.67 | 354.9 | 13.03 | 12.23 | 11.04 |
| RF-B | 19.66 | 349.7 | 13.45 | 12.66 | 11.48 |
| HistGB-A | 19.39 | 328.3 | 13.30 | 12.56 | 11.46 |
| HistGB-B | 19.49 | 361.8 | 13.11 | 12.29 | 11.08 |
| XGB-A | 19.50 | 336.7 | 12.91 | 12.15 | 11.02 |
| XGB-B | 19.62 | 351.9 | 13.45 | 12.66 | 11.47 |
| LedoitWolf-250 | 19.55 | 89.6 | 11.03 | 10.83 | 10.53 |
| LH1500-EWMA40 | 19.23 | 108.4 | 11.42 | 11.18 | 10.82 |

**Table S7.** Historical-path conditional long-only GMVP, 15% monthly target cap, gross annualized realized volatility, one-way turnover and hypothetical 0/10/25 bps per-side net CAGR. French 25 style portfolios are constructed series; neither the paths nor the cost assumptions establish executable trading P&L.

# S7. Observed exploratory month-block uncertainty sensitivity

| Model – benchmark | Metric | Block (months) | Difference | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| XGB-A – Ridge_FullA | Marginal QLIKE | 3 | -1,595.6847 | [-10,406.741, 3,838.098] |
| XGB-A – Ridge_FullA | Marginal QLIKE | 6 | -1,595.6847 | [-9,516.090, 3,838.057] |
| XGB-A – Ridge_FullA | Marginal QLIKE | 12 | -1,595.6847 | [-10,406.785, 4,728.883] |
| XGB-B – XGB-A | Marginal QLIKE | 3 | -1,873.2586 | [-4,728.917, 0.011] |
| XGB-B – XGB-A | Marginal QLIKE | 6 | -1,873.2586 | [-4,637.349, 0.008] |
| XGB-B – XGB-A | Marginal QLIKE | 12 | -1,873.2586 | [-5,619.733, 0.009] |
| RF-B – RF-A | Marginal QLIKE | 3 | 0.0053 | [-0.008, 0.022] |
| RF-B – RF-A | Marginal QLIKE | 6 | 0.0053 | [-0.009, 0.024] |
| RF-B – RF-A | Marginal QLIKE | 12 | 0.0053 | [-0.011, 0.025] |
| HistGB-B – HistGB-A | Marginal QLIKE | 3 | -0.0145 | [-0.044, 0.016] |
| HistGB-B – HistGB-A | Marginal QLIKE | 6 | -0.0145 | [-0.046, 0.019] |
| HistGB-B – HistGB-A | Marginal QLIKE | 12 | -0.0145 | [-0.049, 0.022] |
| XGB-A – EWMA40 | Marginal QLIKE | 3 | 1,873.1173 | [-0.243, 4,728.776] |
| XGB-A – EWMA40 | Marginal QLIKE | 6 | 1,873.1173 | [-0.251, 4,637.295] |
| XGB-A – EWMA40 | Marginal QLIKE | 12 | 1,873.1173 | [-0.301, 5,619.599] |
| XGB-A – LedoitWolf-250 | 25D Gaussian | 3 | 370,977.6167 | [0.023, 972,435.742] |
| XGB-A – LedoitWolf-250 | 25D Gaussian | 6 | 370,977.6167 | [0.331, 929,795.577] |
| XGB-A – LedoitWolf-250 | 25D Gaussian | 12 | 370,977.6167 | [-0.687, 1,112,375.183] |
| XGB-A – LH1500-EWMA40 | 25D Gaussian | 3 | 370,975.8373 | [-1.692, 972,433.672] |
| XGB-A – LH1500-EWMA40 | 25D Gaussian | 6 | 370,975.8373 | [-1.649, 929,792.668] |
| XGB-A – LH1500-EWMA40 | 25D Gaussian | 12 | 370,975.8373 | [-2.833, 1,112,373.455] |
| XGB-B – XGB-A | 25D Gaussian | 3 | -370,975.4953 | [-972,432.523, 0.263] |
| XGB-B – XGB-A | 25D Gaussian | 6 | -370,975.4953 | [-929,794.246, 0.171] |
| XGB-B – XGB-A | 25D Gaussian | 12 | -370,975.4953 | [-1,112,373.372, 0.245] |
| XGB-A – LedoitWolf-250 | GMVP vol. (pp) | 3 | -0.0491 | [-0.331, 0.281] |
| XGB-A – LedoitWolf-250 | GMVP vol. (pp) | 6 | -0.0491 | [-0.321, 0.275] |
| XGB-A – LedoitWolf-250 | GMVP vol. (pp) | 12 | -0.0491 | [-0.290, 0.240] |

**Table S8.** Conditional paired month-block percentile 95% intervals from 5,000 fixed-path draws for each of 3, 6 and 12 months. No model selection, training or GMVP optimization was repeated inside the bootstrap; no adjustment for multiple comparisons or prospective holdout is claimed. The rare floor months remain included.

# S8. Feature attribution and numerical precision

## S8.1 Interpretation protocol and aggregation

TreeSHAP follows Lundberg and Lee (2017); Random Forest TreeSHAP is computed with historical training-background interventional calculations; XGBoost uses its native exact tree contribution path. Both explain **pre-floor raw predictions** rather than nonnegative forecasts. The explanation-stage audit reports 56 annual reconstructed model states, 16,800 reconciled raw predictions and 70,950 feature-contribution cells. HistGB-A/B instead use 18,150 historical-median one-feature perturbation records and are consistently marked **NOT SHAP**; the perturbations do not sum to the prediction.

The resulting normalized mean absolute SHAP feature shares are calculated month-first to avoid treating correlated portfolio rows as independent states. Selected contribution shares: XGB-A own 20-day risk **31.21%**, XGB-A prior-month return **21.13%**, XGB-B PCA eigengap **6.33%**, RF-B PCA projector distance **9.47%**. These are model-specific attributions rather than causal magnitudes.

## S8.2 TreeSHAP float32 additivity precision

| Model | Contribution cells | Strict-failing cells | Distinct predictions beyond 1e-10 | Maximum absolute residual |
| --- | ---: | ---: | ---: | ---: |
| RF-A | 8250 | 0 | 0 | 1.15304e-11 |
| RF-B | 9900 | 0 | 0 | 1.75029e-11 |
| XGB-A | 24000 | 5320 | 532 | 1.03546e-09 |
| XGB-B | 28800 | 5760 | 480 | 1.4827e-09 |

**Table S9.** TreeSHAP numerical precision audit. A per-prediction additivity residual is repeated across feature rows: **5,320 cells = 532 predictions** for XGB-A and **5,760 cells = 480 predictions** for XGB-B. The absolute $10^{-10}$ screening criterion is **not met** on those predictions. A separate, stated float32 summation/backward-error allowance is used to assess arithmetic consistency. It does not change fitted predictions or Gaussian scores, and the tighter threshold is not claimed to have passed.

# S9. Reproducibility, sourcing and research integrity

- **Data and source identity:** The FF25 official source archive is identified by SHA256 `820936bd308756c3f66afbb211c9a2a929fed5f8fcf6253fc8a1dfbe2f7c7276`; the pipeline independently checks reconstructed features, model parameter selection, predictive outputs and score accounting.
- **Execution environment:** Apple Silicon, Python 3.13.11, scikit-learn 1.8.0, XGBoost 3.1.3, with training-window scaling where specified and past-only model fitting. Seeds and numerical tolerances are documented in the reproducibility code.
- **Scientific outputs:** The forecasting stage produced 28,800 marginal forecasts and 1,152 hybrid covariance matrices. The risk-evaluation stage scored 14 models over 2,011 days and audited 1,344 monthly GMVP solutions. The explanation stage reconciled 56 fitted annual model states and 16,800 raw predictions.
- **Interpretability limitation:** TreeSHAP is descriptive; some XGBoost additivity residuals exceed the absolute $10^{-10}$ threshold but satisfy the documented float32 backward-error allowance. HistGB sensitivity is not SHAP.
- **Methodological boundaries:** The source is not a verified point-in-time vintage; all 2026 outcomes are excluded. The 2018–2025 analysis is retrospective and exploratory. Paired month-block bootstraps do not refit models. FF25 portfolios are constructed research series rather than directly investable securities.
- **Availability:** Reproduction requires the separately obtained official FF25 dataset. Third-party redistribution rights, references, acknowledgments and authorship disclosures should be checked before a public release.
