---
title: "When Is Factor Drift Informative?"
subtitle: "Machine Learning and Dynamic Factor Models for Portfolio Risk Forecasting"
author: "Conglin Bao"
date: "November 2026"
keywords: "factor instability, financial risk, principal components, machine learning, covariance forecasting, validation, interpretability"
abstract: |
  This study asks when information about estimated factor-space drift improves portfolio risk forecasting and decisions. Using 25 Kenneth French size-by-book-to-market portfolios, we integrate short- and long-window principal-component diagnostics, controlled machine-learning forecasts of next-month marginal second moments, covariance reconstruction, constrained minimum-variance portfolio evaluation and feature attribution. The 2018–2025 retrospective evaluation spans 96 months and 2,011 trading days. HAR-style covariance forecasts obtain the lowest mean daily 25-dimensional Gaussian score among the 14 evaluated models (approximately -242.147). In contrast, XGB-A and Ridge-FullA exhibit severe score failures associated with seven raw negative variance predictions, floored at 1e-10: three Ridge-FullA events in June 2020, one XGB-A event in October 2022 and three XGB-A events in April 2023. We document why multivariate likelihood penalties need not move proportionately with constrained portfolio volatility. Results are retrospective and descriptive, not prospective evidence of forecast superiority, causal structural change or investable trading alpha.
---

*Independent empirical finance working paper · November 2026 · Not peer reviewed. All empirical results and figures come from the documented Apple Silicon research execution. The 2018–2025 evaluation is retrospective and exploratory, not an untouched prospective holdout.*

# 1. Introduction

Covariance forecasts serve different purposes in finance. They summarize ex ante joint variation in asset returns, they enter portfolio variance calculations, and they guide allocations when investors choose among risky exposures. Each purpose magnifies a different aspect of estimation error. In a multivariate Gaussian score, the inverse covariance matrix penalizes returns along directions assigned very low forecast variance. In a fixed portfolio, only one quadratic functional of that matrix matters. In portfolio optimization, the estimate changes the chosen positions, so the relation between statistical forecast quality and realized portfolio risk additionally depends on constraints, trading costs and estimation error.

Dynamic factor models offer a natural response to high dimensionality: they estimate a small number of common loading directions and combine them with evolving factor and residual risks. Yet an operational question remains unresolved by the mere ability to detect statistical change: **when should an analyst replace an existing factor basis?** Short windows may adapt to changing exposures while yielding unstable eigenvectors, especially near weak or closely spaced eigenvalues. Long windows reduce estimation noise at the cost of averaging across market states. The relevant decision is not just whether two PCA estimates differ, but whether switching between them improves the specific *future risk objective*.

Our factor-drift analysis makes that decision explicit. A rotation-invariant distance between a 250-day and a 1,500-day principal-component subspace triggers a binary update. The results are negative relative to strong covariance benchmarks. During the 2018–2025 evaluation period only seven monthly alerts occur, clustered in four runs; March 2020 contributes approximately 95.53% of the gate's signed net excess Gaussian loss versus long-history PCA plus EWMA. The primary score deterioration is associated with the precision-weighted quadratic term, not an unambiguously established factor-loading break. The rule and its validation-selected settings are held constant when assessing the observed failures.

Our second analysis asks whether **continuous diagnostic information** can inform a distinct forecasting task. A switch/no-switch rule treats factor instability as an instruction for changing an estimator. A pooled nonlinear regression could instead use projector distance and the eigenvalue gap as predictors of the next calendar month's marginal portfolio risk, possibly conditioned on recent volatility, return sign and size/book-to-market group. This is a more restricted and falsifiable question than the claim that machine learning is generally better than factor models. It also admits a clean negative answer: feature importance in a trained tree does not guarantee that additional features improve held-out forecasts.

We structure the integrated analysis around four questions. **RQ1 (diagnostic action):** does a binary factor-drift alarm improve future covariance forecasts? **RQ2 (predictive flexibility):** when features are held constant, does XGBoost outperform a full-feature Ridge regression, and how do both compare with simple volatility baselines? **RQ3 (incremental information):** does adding historical projector distance and eigen-gap information improve the same learner with the same hyperparameters? **RQ4 (risk transfer):** when marginal second-moment forecasts are combined with a common correlation estimate, do they improve complete covariance scoring and the risk of a constrained portfolio?

The central evidence is mixed and often adverse to complexity. The 2012–2017 validation results favor some nonlinear learners over matched Ridge, but the best conventional QLIKE benchmark is a simple EWMA. When the fixed models are evaluated retrospectively over 2018–2025, HAR-style forecasts have strong marginal and multivariate scores. More importantly, two models issue a small number of *negative* raw variance forecasts under raw squared-error regression; a fixed positive prediction floor then implies unrealistically small directional risk. The consequences are dramatic in a 25-dimensional Gaussian score and much less dramatic in capped minimum-variance realized volatility. A model's ability to represent nonlinearities is therefore not equivalent to robust risk forecasting.

Our research contribution is not the invention of PCA, HAR, random forests, XGBoost or a nonlinear correlation model. It is a controlled, reproducible comparison that joins **diagnostic-to-action**, **diagnostic-as-feature**, and **risk-decision** evaluations with the same family of historical research portfolios. The design reports adverse models and adverse months rather than deleting them. Because the research questions and analyses were developed with awareness of the 2018–2025 outcomes, the cross-model results are **retrospective exploratory evidence**, despite correct chronological walk-forward fitting. They are not an independently untouched prospective holdout.

# 2. Related literature and research boundary

## 2.1 Factor estimation, weak loadings and instability

Principal-component methods estimate parsimonious common variation in large panels, but the loading spaces are sample dependent. Bai and Ng (2002, 2023) study factor-number selection and weaker-loadings conditions. Anderson, Kim and Ryu (2026) examine long-history PCA under weak and potentially changing factor exposures. Their arguments motivate a long-window risk benchmark; our FF25 application is a deliberately simpler adapted comparison, not a replication of their empirical universe or theoretical results. Nakagawa, Kato and Imamura (2026) study subspace regularization using prior exposure information, including style-portfolio applications, making clear that prior-guided rolling PCA is not itself an innovation here.

The statistical literature already considers structural instability in large factor models. Pelger and Xiong (2022) develop state-varying factor representations; Barigozzi and Trapani (2020) study sequential factor-model monitoring; and Barigozzi, Cho and Trapani (2026) propose methods for multiple changes and error control. Perturbation results such as Yu, Wang and Samworth (2015) explain why estimated eigenspaces can be sensitive to small eigenvalue separation. Consequently, our projector-distance alarm is **not** a new statistically calibrated structural-break estimator, and a noisy eigenspace change is not proof of an economically identified shock.

## 2.2 Volatility forecasting and nonlinear predictors

HAR-RV (Corsi, 2009) combines volatility measured over multiple horizons in an interpretable linear representation of persistence. The present exercise instead predicts the **mean of squared daily style-portfolio returns during the next month**; it is a HAR-*style* approximation, not a high-frequency realized-volatility application. Patton (2011) motivates careful loss-function and imperfect-proxy comparisons, including QLIKE-type evaluations.

Random forests (Breiman, 2001), gradient boosting (Friedman, 2001) and regularized XGBoost (Chen and Guestrin, 2016) can approximate nonlinear predictor interactions. However, neither model capacity nor variable importance provides a forecast-superiority guarantee. Branco, Rubesam and Zevallos (2024) report that nonlinear approaches need not systematically beat simpler linear volatility specifications, particularly for economically relevant horizons. Kılıç (Federal Reserve working paper revised September 2026) likewise compares machine-learning forecasts with nonlinear econometric alternatives and emphasizes horizon- and regime-dependent results. The source-access evidence matrix distinguishes full-text access from publisher abstracts; these external studies use different assets, information sets and volatility proxies, and so do not supply empirical conclusions for FF25.

Existing time-varying-factor-augmented volatility studies also limit any novelty claim about combining factor information with prediction. The narrower distinction pursued here is **within-learner continuous PCA-diagnostic ablation** on aligned historical months, followed by a risk-matrix and decision-objective bridge. Even that contrast is a sample-specific empirical exercise, not evidence that using eigengaps as features is original in the broad literature.

## 2.3 Covariance loss and portfolio decisions

Ledoit and Wolf (2004) provide a well-conditioned covariance shrinkage estimator, a strong benchmark distinct from a purely factor-based covariance. Work on large dynamic covariance matrices and factor shrinkage emphasizes that improving component forecasts does not necessarily improve every matrix direction. Once a covariance estimate enters an optimizer, constraints and rebalancing conventions can change economic rankings. We compare three explicitly different objectives: portfolio-by-portfolio marginal risk, the full inverse-covariance Gaussian loss, and realized volatility of a **model-dependent** constrained GMVP. The last is illustrative because French size-by-book-to-market portfolios are constructed research return series, not directly purchasable individual securities.

Diebold and Mariano (1995), White (2000) and Hansen, Lunde and Nason (2011) also motivate caution about repeated comparisons, model searches and dependent forecasting losses. The block intervals reported below are exploratory percentile intervals computed on fixed prediction paths; they are not fully refitted bootstrap tests or formal multiplicity-controlled model confidence sets.

# 3. Data, information structure and governance

## 3.1 Portfolio universe, units and sample periods

The empirical universe contains 25 value-weighted research portfolios formed on size and book-to-market from the Kenneth French Data Library. We preserve the official 5-by-5 ordering. Daily returns are converted from **percent values to decimal simple returns** before squaring or estimating covariance. The source is a single retrospectively revised archive, identified by SHA256 `820936bd308756c3f66afbb211c9a2a929fed5f8fcf6253fc8a1dfbe2f7c7276`. Such a current historical file does not establish what the market participant could actually download at each past decision date; both return-vintage and publication-delay concerns remain.

The factor-drift analysis covers January 2000–December 2025, with 6,539 trading days. We designate 2000–2011 for initial model development, 2012–2017 for validation and 2018–2025 for a 96-month, 2,011-day retrospective evaluation. **The supervised forecast features also use 1994–1999 solely as past-only rolling-history warm-up**; no supervised pre-2000 labels are fitted. The supervised panel contains 312 distinct target months and 7,800 portfolio-month records over 2000–2025. Because all 25 portfolios respond to common market shocks, 7,800 rows are not 7,800 independent temporal observations. Monthly grouping is maintained in training eligibility, evaluation aggregation and uncertainty resampling.

All analyses were executed through one documented Apple Silicon eight-step research pipeline. The input data are identified by a SHA256 digest, and the processing, training and evaluation stages retain their specified model settings. The 2018–2025 outcomes were available during research development; **results are therefore retrospective and exploratory** even where individual predictions obey past-only information rules. The 2026 segment is excluded from the analyses.

**Read-only data quality audit.** The research pipeline also generates descriptive return checks without deleting observations, winsorizing shocks, imputing missing returns, or globally standardizing returns before the models. From the full available historical archive (July 1926–December 2025), one portfolio-day value is marked nonfinite. None is present in the three 2000–2025 study periods below. The approximately 160,000 portfolio-day observations in these periods are *return records*, not independent portfolios or independent time-series experiments. A daily return above 10% in absolute value is reported, not discarded.

| Research period | Trading days | Valid portfolio-day returns | Missing/nonfinite | Absolute daily returns above 10% |
|:--|--:|--:|--:|--:|
| Development: 2000–2011 | 3,019 | 75,475 | 0 | 72 |
| Validation: 2012–2017 | 1,509 | 37,725 | 0 | 0 |
| Retrospective evaluation: 2018–2025 | 2,011 | 50,275 | 0 | 88 |

**Data audit table.** Values come from the pipeline `step01_data_quality_by_period.csv`. Standard deviation and annualized volatility are calculated for descriptive reporting, while model-specific training-window feature scaling is performed only where the model protocol requires it. These diagnostic counts do not certify the historical public release timing of the French archive.

## 3.2 Predicting the next-month second moment

For portfolio $i$ and target calendar month $m$, define the observed target

$$
y_{i,m}=\frac{1}{n_m}\sum_{d\in m}r_{i,d}^{2},\qquad r_{i,d}\in\mathbb{R}\text{ is a decimal daily return}.
$$

This is an average **daily second-moment proxy** for the upcoming month. It is neither the sum of squared monthly returns, nor an intraday realized-variance estimate, nor necessarily a centered conditional variance when expected returns are nonzero. The supervised models fit raw $y$ on its squared-decimal scale. Forecasts are mapped to $\widehat v_{i,m}=\max\{\widehat y^{\mathrm{raw}}_{i,m},10^{-10}\}$; the floor was declared before forecast construction and risk scoring and its seven triggers remain in all headline evaluations.

The primary marginal risk evaluation is equal-weight across calendar months:

$$
\mathcal{L}_{\mathrm{marg}}=\frac{1}{M}\sum_{m=1}^{M}\left[\frac{1}{25}\sum_{i=1}^{25}\left(\log\widehat v_{i,m}+\frac{y_{i,m}}{\widehat v_{i,m}}\right)\right].
$$

Original-scale MAE and MSE are secondary. Every target month's first observed daily return strictly follows the recorded prior-month feature cutoff, and its complete label is eligible for subsequent fitting only after the target month ends, under the retrospective archive-availability convention. The numerical as-of checks do not certify historical public data release timing.

## 3.3 Locked features and time splits

Feature **A** is identical for Ridge-FullA, RF-A, HistGB-A and XGB-A: lagged own-portfolio 20/60/250-day squared returns; a normalized 250-day EWMA of squared returns with 40-day half-life; past 60-day downside squared returns; previous-month compounded return; fixed equal-weight market-portfolio 20/60-day squared-return summaries; and fixed ordinal size and book-to-market buckets. The last two are style descriptors rather than look-ahead security memberships.

Feature **B** adds *only* two shared, past-only month-end diagnostics:

$$
D_m=\left\|\widehat U_{250,m}\widehat U_{250,m}^{\top}-\widehat U_{1500,m}\widehat U_{1500,m}^{\top}\right\|_F,
\qquad
G_m=\frac{\widehat\lambda_{5,250,m}-\widehat\lambda_{6,250,m}}{\widehat\lambda_{1,250,m}},
$$

where $k=5$ is selected using the validation-period factor diagnostics. These variables are common across the 25 portfolio rows for month $m$, not 25 independent monthly drift observations. As-of features use observations before the predicted month. No random portfolio-row train/test split, 2026 labels, target-month returns or post hoc selected technical features enter the forecasting rule.

## 3.4 Locked model comparison and refit schedule

The six conventional or linear marginal methods are persistence, Rolling-250, EWMA40, pooled HAR-style OLS, HAR-Ridge and Ridge-FullA. HAR uses past-own-risk regressors; Ridge-FullA uses the exact ten A variables, ensuring that the main XGB-A versus Ridge-FullA contrast does not reward XGBoost merely for seeing more predictors than a parsimonious HAR model. Training-only scaling is applied in Ridge as documented, and intercepts are unpenalized. Ridge penalties come from the locked $\{0.1,1,10\}$ grid.

The three nonlinear families are Random Forest (300 trees, max depth $\{3,5\}$ and minimum leaf $\{25,50\}$), HistGradientBoosting (200 iterations, learning rate 0.05, $\{7,15\}$ terminal leaves and L2 $\{0,1\}$), and XGBoost (300 trees, rate 0.05, depth $\{2,3\}$ and child weight $\{25,50\}$, with fixed subsampling, CPU histogram solver and random seed 20261108). Four A candidates per family were chosen by the same month-equal validation QLIKE. The selected A parameters were then **held fixed** for corresponding B fits. No B-only tuning is allowed.

Supervised models refit each January on an expanding pool of *completed historical target-month labels* through the previous December; they do not change coefficients within the subsequent year, although historical predictors update monthly. Model selection uses 2012–2017 validation. The 2018–2025 retrospective ML forecasts follow the fixed rule with selected parameters and are not optimized using aggregate 2018–2025 model rankings. The ML forecast algorithm uses only labels available before each forecast date; forecasts are then scored in a separate evaluation step; this procedural discipline cannot restore an untouched test after the period had already informed research design.

# 4. Factor-drift diagnostic: pre-specified baseline evidence

## 4.1 Forecast construction and trigger

The factor-drift analysis compares nine covariance estimators, including 250- and 1,500-day sample and PCA variants, a Ledoit–Wolf 250-day shrinkage estimator, factor-risk EWMA variants, subspace-regularized PCA using a style-sort prior, and two mechanically gated updates. The common factor-risk EWMA half-life is 40 trading days, with recent factor covariance and residual terms refreshed monthly. We distinguish these independently coded adaptations from exact reproductions of Anderson et al. (2026) or Nakagawa et al. (2026).

At each month-end, the short/long $k=5$ PC projection distance is compared with the 95th-percentile validation cutoff **1.5405369**. Gated Switch chooses the short loading basis in an alert month; Gated Hold changes its retained basis on an alert. The threshold is not recalibrated from subsequent test performance. It is a *statistical disagreement* threshold, not a sequential family-wise-error-controlled economic factor-break test.

The primary outcome is the next month's daily 25-dimensional Gaussian score

$$
\ell_d(\widehat\Sigma_m)=\log\lvert\widehat\Sigma_m\rvert+r_d^{\top}\widehat\Sigma_m^{-1}r_d,
$$

with $\widehat\Sigma_m$ fixed before the month begins. The model ranking on this objective should not be confused with the marginal squared-return proxy, the fixed equal-weight risk score or portfolio returns.

## 4.2 What did the binary gate achieve?

Table 1 reports the nine factor-drift and conventional covariance estimators. Ledoit–Wolf has the best mean daily 25D Gaussian score among these nine estimators, followed by long-history PCA with EWMA factor volatility. The two gated methods do not overturn that benchmark conclusion. The factor-drift and marginal-risk evaluations answer distinct questions and use distinct covariance construction rules.

| Model | Daily 25D loss ↓ |
| --- | ---: |
| LedoitWolf-250 | -241.278 |
| LH1500-EWMA40 | -239.499 |
| Sample-250 | -239.358 |
| GatedSwitch-EWMA40 | -238.208 |
| SRPCA-prior-EWMA40 | -237.907 |
| PCA250-EWMA40 | -237.546 |
| GatedHold-EWMA40 | -237.058 |
| PCA-250 | -237.026 |
| PCA-1500 | -233.637 |

**Table 1. Baseline nine-estimator comparison (fixed methods):** mean daily 25D Gaussian loss over 2,011 common daily returns, 2018–2025; smaller is better. This is the factor-drift diagnostic component of the integrated analysis; it is separate from the marginal-risk machine-learning evaluation.

The alert rule fires only in September 2018, March 2020, July–September 2023, and January–February 2025. Seven alert months cluster in four consecutive runs, so there are fewer than seven plausibly independent alert episodes. The gate-minus-long-PCA full-period *summed* 25D loss difference is approximately **+2,594.988**, of which **+2,478.922** occurs in March 2020 (95.5273% of the *signed net* excess, not 95.53% of all absolute errors). In March the 22 realized daily vectors produce a summed gate-minus-long **quadratic** difference of **+2,513.062** and a log-determinant difference of **−34.140**. The net is **+2,478.922**. The high inverse-variance penalty reveals where the score failed numerically; it does **not** establish that an economically labeled factor loading changed.

The two models predict nearly equal risk for a fixed equal-weight portfolio at February 2020 month-end (approximately 17.63% versus 17.65% annualized), while their full covariance direction estimates disagree sharply. Thus, a single portfolio functional can look stable when the entire precision matrix is not. This is also why a detector optimized on rotation-invariant subspace distance need not select a model optimized for next-month risk.

## 4.3 Known-DGP and repeated-monitoring limits

The simulations examine four stylized mechanisms: no change, volatility-only change, large loading rotation only, and both changes. The no-change scenario has a per-decision false alarm near 5.56% but **28.75%** of 80 evaluation paths alert at least once during repeated monitoring. For deliberately large rotations (60° and 70°), all 80 corresponding paths eventually trigger. Neither result implies comparable power for small gradual factor shifts or real-market causal breaks. These checks and their fixed-design bootstrap intervals are reported without retuning the detector after inspecting evaluation losses.

# 5. From marginal risk forecasts to full covariance matrices

## 5.1 Common-correlation covariance bridge

The ML models predict positive marginal daily second-moment proxies, not all cross covariances. Because the prediction targets are mean squared returns rather than mean-centered variances, the resulting matrix is a **zero-mean risk-moment approximation**, not an identified conditional covariance after separately estimating conditional expected returns. All 25D Gaussian scores are interpreted as zero-mean Gaussian quasi-scores, with the constant term omitted; the same convention is applied to every model. To place them on the same multivariate score scale as stand-alone covariance benchmarks, the forecasting design uses a common historical correlation estimate for every marginal learner. At the end of month $m-1$, a 250-trading-day Ledoit–Wolf covariance estimator $S_m$ is fitted from the same past FF25 daily return vectors and normalized to a correlation matrix $R_m$. Then

$$
\widehat\Sigma_{k,m}=\operatorname{diag}(\sqrt{\widehat v_{k,m}})\,R_m\,\operatorname{diag}(\sqrt{\widehat v_{k,m}}),
$$

for learner $k$ and its 25 predictions. For positive marginal forecasts and positive-definite $R_m$, this matrix is symmetric positive definite and has the exact desired diagonal. The forecasting audit verified all **96 shared** correlation matrices and **1,152 hybrid** covariance matrices, plus **192 stand-alone** Ledoit–Wolf and Long-PCA comparator matrices. No test-month realized correlation is used; no fallback or post hoc positive-definite projection is applied.

This design isolates differences in **marginal variance modeling** within the 12 hybrid methods, because each shares the same forecast correlation. It does **not** show that RF or XGBoost learned a nonlinear correlation matrix. Comparing the hybrid forecasts with stand-alone Ledoit–Wolf or long PCA also changes the entire covariance *system*—the correlation specification as well as marginal risk. This limitation is central to any attribution of performance differences.

## 5.2 Three distinct risk objectives

The risk-evaluation stage reports (i) the month-equal per-portfolio QLIKE above, (ii) a daily, day-weighted multivariate Gaussian score on the **same 2,011** realized 25-vectors, and (iii) a fixed equal-weight univariate daily variance score. The full score is computed with Cholesky factorizations and triangular solves rather than explicit inversion; tests with the two conditionally ill-conditioned matrices showed numerical solver agreement but did not justify the implausibly small input variances.

A fourth, decision-level exercise estimates a separate **long-only global-minimum-variance portfolio** from each forecast matrix. Monthly target weights sum to one and have an individual 15% upper bound *at rebalance*. The weights subsequently drift passively with realized daily returns. Half-L1 trade turnover is charged at hypothetical 0, 10 or 25 basis points per traded side. Unlike the fixed equal-weight risk functional, each model selects a different portfolio. The observed gross volatility, calibration and cost-accounted CAGR must therefore not be interpreted as outcomes of the same fixed holdings. No expected return model or alpha search is part of the exercise.

# 6. Traditional baselines, nonlinear forecasts and drift ablations

## 6.1 Validation and hyperparameter selection

The linear- and tree-model validation stages choose their hyperparameters on **2012–2017 validation**, under identical calendar-month grouping and January refits. The strongest observed validation QLIKE among the conventional baselines is EWMA40 (**−8.239997**). The selected Ridge alphas are **0.1** for HAR-Ridge and **10** for the full-A Ridge. The A-only selection chooses RF depth 5/minimum leaf 25; HistGB seven leaves/L2=0; and XGB depth 3/minimum child weight 50. The B versions use the corresponding A parameters unchanged.

The model-selection period cannot independently establish superiority because candidate parameters are chosen on the same validation months. The resulting choices are carried unchanged into the 2018–2025 evaluation: no test-period Gaussian score or GMVP outcome is used to reselect the hyperparameters. The A/B feature ablation holds learner settings fixed to make the incremental role of the two PCA diagnostics interpretable.

*The model-parameter choices are reported in the text; validation charts are not used to infer independent test performance.*

## 6.2 Marginal risk forecasts in the retrospective evaluation

Table 2 reports all 12 monthly marginal-variance methods from the research execution on **Apple Silicon**. The target is the next calendar month's mean of daily squared decimal returns. QLIKE is equally weighted across 96 calendar months; columns retain observed-scale MAE and count raw nonpositive variance forecasts floored at the fixed $10^{-10}$.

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

**Table 2. Marginal forecasting:** 2018–2025 exploratory, 96 months, all floor events retained. The primary metric is month-equal marginal QLIKE (smaller is better).

HAR-style methods score near **−7.40069**, RF-A scores **−7.38326**, XGB-B scores **−7.36783**, and XGB-A scores an extremely poor **+1,865.891**. Ridge-FullA scores **+3,461.575**. Their MAE values are not comparably explosive, illustrating why the prediction floor and loss definition matter. The seven raw negative outputs occur in the three months documented below.

The descriptive matched-feature XGB-A minus Ridge-FullA difference is **−1,595.685**, whereas XGB-B minus XGB-A is **−1,873.259**; both are dominated by rare, model-specific floored predictions rather than reliable nonlinear superiority or drift-feature value. Selection uses 2012–2017; no 2018–2025 risk score was used to retune a hyperparameter. This evaluation period is **not a prospective sealed holdout**.


# 7. Multivariate scoring, portfolio value and uncertainty

## 7.1 Complete 25-dimensional covariance scoring

![Observed mean daily 25-dimensional Gaussian loss for 14 covariance models. Lower is better; failures are retained, so the scale is strongly affected by two extreme models.](figures/gaussian_loss_14_models.png){width=86%}

The evaluation scores the same 14 methods on 2,011 daily 25-dimensional observations within 96 test months. Twelve marginal models are bridged to a 25×25 covariance matrix with historical common Ledoit–Wolf correlation; the stand-alone covariance benchmarks LedoitWolf-250 and LH1500-EWMA40 remain distinct methods. All seven variance-floor events are retained in the full-covariance score.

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

**Table 3. Covariance Gaussian score:** day-weighted 25D multivariate Gaussian loss and separately scored fixed equal-weight exposure (smaller is better). These two loss functions should not be conflated.

HAR-OLS and HAR-Ridge score approximately **−242.147**, followed by EWMA40 at **−241.679** and the stand-alone LedoitWolf-250 at **−241.278**. The XGB-A mean daily 25D loss is **+370,736.339**, while Ridge-FullA remains **+477,211.033**. These are Gaussian score units, not portfolio cash losses. The large positive values arise from quadratic precision penalties when some forecast eigenvalues become near zero after the fixed positive forecast floor.

## 7.2 Fixed-exposure risk versus optimized portfolio risk

![Observed gross annualized volatility of constrained GMVP portfolios across the 14-model comparison. This is a descriptive backtest, not implementable investment performance.](figures/gmvp_realized_volatility.png){width=82%}

A fixed equal-weight forecast evaluates $w_{EW}^{\top}\widehat\Sigma_m w_{EW}$ in one direction; a full 25D Gaussian score penalizes errors in every observed risk direction. Thus the comparatively reasonable fixed-EW score for Ridge-FullA is compatible with its severe full-matrix precision failure.

The illustrative **long-only monthly minimum-variance portfolio** uses a 15% per-portfolio rebalance cap. Table 4 reports gross annualized realized volatility, realized-to-predicted risk ratio, annual one-way turnover and hypothetical net CAGR assuming 10 basis points of trading cost per side. These are research-portfolio path statistics, not implementable security-level trading alpha or an expected-return test.

| Model | Gross vol. % ↓ | Risk ratio | Annual turnover % | Net CAGR % (10 bps) |
| --- | ---: | ---: | ---: | ---: |
| LH1500-EWMA40 | 19.23 | 1.031 | 108.4 | 11.18 |
| EWMA40 | 19.24 | 1.059 | 143.9 | 12.02 |
| Persistence | 19.27 | 1.090 | 373.7 | 12.27 |
| HAR_Ridge | 19.29 | 1.003 | 256.4 | 12.68 |
| HAR_OLS | 19.29 | 1.003 | 256.4 | 12.68 |
| HistGB-A | 19.39 | 1.050 | 328.3 | 12.56 |
| HistGB-B | 19.49 | 1.071 | 361.8 | 12.29 |
| XGB-A | 19.50 | 1.063 | 336.7 | 12.15 |
| Ridge_FullA | 19.53 | 1.066 | 376.7 | 12.84 |
| Rolling250 | 19.54 | 1.071 | 87.9 | 10.73 |
| LedoitWolf-250 | 19.55 | 1.066 | 89.6 | 10.83 |
| XGB-B | 19.62 | 1.088 | 351.9 | 12.66 |
| RF-B | 19.66 | 1.087 | 349.7 | 12.66 |
| RF-A | 19.67 | 1.081 | 354.9 | 12.23 |

**Table 4. Fourteen-model GMVP illustration:** values are calculated from the risk-evaluation output; turnover is annual one-way turnover in percentage points of capital traded per year. Lower volatility does not automatically imply better net returns.

Long PCA + EWMA has the lowest realized gross annualized GMVP volatility of about **19.23%**. XGB-A is approximately **19.50%**, with annual one-way turnover about **336.7%** and 10-bps net CAGR around **12.15%**. LedoitWolf-250 is about **19.55%**, turnover **89.6%**, net CAGR **10.83%**. These ex post descriptors do not establish prospective performance superiority. Model weights depend on the model-specific predicted covariance, with the rebalance cap applying to each portfolio separately.




## 7.3 Statistical uncertainty and conditional interpretations

Exploratory paired circular calendar-month block bootstraps resample fixed model predictions and realized outcomes, **not** the model-fitting or tuning process. Each contrast uses 5,000 draws with 3-, 6- and 12-month blocks; Table 5 shows the **six-month** intervals, and the appendix lists all 27 intervals. Interval estimates are conditional on the retrospectively analyzed period and do not adjust for multiple comparisons.

| Model – benchmark | Metric | Difference | 95% interval |
| --- | ---: | ---: | ---: |
| XGB-A – Ridge_FullA | Marginal QLIKE | -1,595.6847 | [-9,516.090, 3,838.057] |
| XGB-B – XGB-A | Marginal QLIKE | -1,873.2586 | [-4,637.349, 0.008] |
| RF-B – RF-A | Marginal QLIKE | 0.0053 | [-0.009, 0.024] |
| HistGB-B – HistGB-A | Marginal QLIKE | -0.0145 | [-0.046, 0.019] |
| XGB-A – EWMA40 | Marginal QLIKE | 1,873.1173 | [-0.251, 4,637.295] |
| XGB-A – LedoitWolf-250 | 25D Gaussian | 370,977.6167 | [0.331, 929,795.577] |
| XGB-A – LH1500-EWMA40 | 25D Gaussian | 370,975.8373 | [-1.649, 929,792.668] |
| XGB-B – XGB-A | 25D Gaussian | -370,975.4953 | [-929,794.246, 0.171] |
| XGB-A – LedoitWolf-250 | GMVP vol. (pp) | -0.0491 | [-0.321, 0.275] |

**Table 5. Exploratory model-minus-benchmark contrasts:** six-month circular month-block percentile intervals. No interval is a preregistered, independently confirmatory test; statements of statistical superiority are unwarranted.

Eight of the nine six-month intervals contain zero, while XGB-A minus LedoitWolf-250 in the 25D Gaussian objective has a positive interval [0.331, 929,795.577]. This one-sided conditional interval does not establish a new prospective result: it is drawn from an already inspected evaluation path with rare catastrophic floor months and no multiplicity adjustment. Floor-dominated comparisons reflect whether those flagged months enter resampled blocks. Interpretation therefore rests on the documented failure mechanisms, not a single p-value surrogate or selective post hoc exclusion.

# 8. Failure mechanisms, feature attribution and scientific limits

## 8.1 March 2020 factor-drift gate error

March 2020 is an instructive case of a **diagnostic-to-action** failure. On February 28 the short/long PCA projector distance only exceeded the calibrated threshold by **0.004496**. The short and long bases had a maximum principal angle around **85.29°** and the forecast covariance matrices were about **5.96%** apart in relative Frobenius norm. Yet the ensuing 25D quadratic loss under the gate was substantially larger. Two covariance predictions can therefore appear similar under an aggregate norm or a fixed equal-weight variance but differ dramatically after precision weighting in specific realized return directions. This numerical decomposition does not establish a genuine economic factor-loading change.


## 8.2 Seven marginal-variance floor events across three months

![All seven observed raw negative monthly variance forecasts by model and month. The fixed positive prediction floor is retained in model scoring.](figures/variance_floor_events.png){width=76%}

The raw variance regression algorithms are not nonnegativity-constrained. In the execution Ridge-FullA emits three negative raw variances in **June 2020**; XGB-A emits **one in October 2022** and **three in April 2023**. All seven forecasts are mapped to the fixed $10^{-10}$ positive floor and are retained for every reported loss.

| Model / month | Floors | Condition number | Logdet sum | Quadratic sum | Gaussian loss sum |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ridge_FullA / 2020-06 | 3 | 1,445,523,426.1 | -6,451.0 | 960,150,350.0 | 960,143,899.0 |
| XGB-A / 2022-10 | 1 | 562,165,908.6 | -5,875.2 | 469,308,950.5 | 469,303,075.3 |
| XGB-A / 2023-04 | 3 | 408,628,930.6 | -6,456.5 | 276,725,443.6 | 276,718,987.1 |

**Table 6. Three anomaly months:** observed floored-forecast counts, covariance condition number, log determinant, quadratic contribution and total multivariate Gaussian loss. The 2020 Ridge-FullA June loss is about **960.14 million**; XGB-A October 2022 is about **469.30 million** and April 2023 about **276.72 million**. The extreme quarterly/annual average scores are dominated by these rare matrices, not average month-to-month forecast error.

The explanation-stage case reconstruction agrees with the risk-evaluation Gaussian decomposition to floating-point accuracy (the largest *absolute* discrepancy for an extreme monthly sum is $1.19\times10^{-7}$ on a result about $9.60\times10^{8}$). The adverse events are genuine out-of-range *predictions* of a regression model, not observed negative variances or actual investment-dollar losses.




## 8.3 Why GMVP risk does not explode proportionally

A 25D Gaussian score penalizes the full inverse-covariance geometry, while a constrained GMVP minimizes variance over a compact long-only feasible set with a 15% single-portfolio cap at monthly rebalance. A severe covariance precision error need not map proportionally into realized portfolio volatility or net return, and the converse also need not hold.

In these case months, the *flagged model's own* target allocations on the identified floored-variance assets are **Ridge_FullA in 2020-06: 45%, XGB-A in 2022-10: 15%, XGB-A in 2023-04: 45%**. This measure is exposure to the flagged asset set, not the per-asset maximum. It shows how an apparently protective 15% cap can still aggregate exposure to multiple suspect portfolios. These findings are conditional on stylized FF25 portfolio returns and do not prove robustness to real-world implementation costs, intraday constraints or structural shocks.

## 8.4 SHAP and noncausal feature interpretation

![Observed TreeSHAP global-feature summary. Feature importance describes the fitted prediction function and is not a causal estimate; the XGBoost additivity tolerance is disclosed.](figures/tree_shap_features.png){width=85%}

TreeSHAP is an additive feature-attribution method (Lundberg and Lee, 2017), not a causal identification strategy. In the explanation stage, 56 annual fitted model states and 16,800 raw pre-floor predictions reconstruct the forecasting-stage predictions to a maximum absolute difference of approximately $1.0\times10^{-16}$. **70,950 feature-contribution cells** are reported from RF-A/B and XGB-A/B TreeSHAP. HistGradientBoosting does *not* use SHAP here: both versions use consistently labeled one-feature historical-median perturbation sensitivity (**18,150 records**), which is not an additive decomposition.

Based on monthly-normalized mean absolute TreeSHAP shares in the explanation output, XGB-A weights recent own 20-day squared risk at **31.21%**, previous-month return at **21.13%**, and recent equal-weight market 20-day squared risk at **15.81%**. XGB-B allocates approximately **6.33%** to the PCA eigengap, while RF-B allocates **9.47%** to projector distance. The drift features are represented in fitted-tree explanations, but these percentages do not identify economic causes or independently prove incremental out-of-sample skill.

XGBoost TreeSHAP contributions use float32 internally. Against an absolute additivity screening tolerance of $10^{-10}$, **532 of 2,400 distinct XGB-A predictions** and **480 of 2,400 XGB-B predictions** exceed the threshold. Maximum residuals are **1.03546e-09** and **1.4827e-09**, respectively. The table counts of **5,320** and **5,760** refer to repeated *feature-contribution cells*, not distinct forecasts. An explicitly reported float32 backward-error allowance $\max\{10^{-10},32\epsilon_{32}(\sum_j|\phi_j|+|b|)\}$ is used for arithmetic interpretation checks; it does **not** establish that the tighter $10^{-10}$ criterion was met. These discrepancies do not change fitted forecasts or Gaussian scores, but they limit precision claims for the attribution.




## 8.5 Research validity and economic identification

Several distinct obstacles limit generalization. First, the data are 25 correlated FF constructed style portfolios and the archive is not a documented point-in-time market-vintage panel. Second, the ML label is an averaged daily second-moment proxy; a raw regression for that proxy can issue illegal negative variances, and backtesting the fixed floor exposes a model-pipeline reliability issue rather than a general theorem about tree learning. Third, using shared Ledoit–Wolf correlation isolates marginal risks within hybrids but leaves nonlinear correlation forecasting outside scope. Fourth, the diagnostic gate is triggered only seven times in four runs; the simulation uses deliberately strong imposed rotations; the empirical inference is sparse and state dependent.

Fifth, the 2018–2025 research outcomes were accessible during study design. Chronological training, separate evaluation scripts and fixed model settings establish *as-of coding discipline*, not a prospectively uninspected hypothesis on that same sample. Sixth, multiple correlated model comparisons, retrospective selection and an incomplete model-refit bootstrap limit formal significance. Seventh, SHAP and one-factor perturbations are interpretability tools, not causal explanations of economic market regimes. Eighth, observed GMVP CAGR and synthetic fees do not establish an executable trade, investable replication of FF portfolios or compensation for expected-return risk.

**Computational reproducibility.** Results were generated in a specified Apple Silicon environment with Python 3.13, scikit-learn 1.8.0 and XGBoost 3.1.3. The pipeline verifies the FF25 source archive, records model parameters and checks the reconstructed feature panel, covariance matrices and explained predictions. Tree ensembles and floating-point explanations can be sensitive to library and numerical-backend behavior; reproduction should therefore report software versions, seeds, input hashes and numerical tolerances. This computational documentation is distinct from external replication, prospective validation and third-party redistribution clearance.

There is also a subtle selection issue: because the validation period chooses the candidate parameters, the same validation period's selected-model score is not an independent inferential test of model-family superiority. Because the evaluation period was available during research development, a seemingly stable full-sample covariance loss winner is likewise not a confirmatory finding. A genuinely prospective design would preregister the final models and risk objective and evaluate later dates or meaningfully different assets without using their outcome information to revise the experiment. No such untouched extension is presented here.

# 9. Conclusion

This study connects estimated factor-space drift with marginal risk prediction, full covariance scoring and portfolio decisions. A threshold-triggered PCA gate does not improve multivariate loss relative to strong benchmarks; a parsimonious HAR-style covariance hybrid performs well on the 2018–2025 retrospective daily Gaussian score. The severe XGB-A and Ridge-FullA losses can be traced to seven retained raw negative forecasts subsequently mapped to the fixed positive variance floor, across June 2020, October 2022 and April 2023. Tree-model feature attributions describe fitted raw predictions, not causal effects or proof that drift adds reliable predictive information.

The contribution is therefore an auditable **negative and mixed** empirical comparison, not a new uniformly dominant estimator or investable alpha strategy. Future work should examine positive-by-construction risk parameterizations, independent point-in-time archives, numerically stable estimation and prospective genuinely uninspected evaluation periods. Public redistribution and final publication remain separately subject to author and third-party rights review.

# References

Anderson, R. M., Kim, B., and Ryu, D. (2026). Long-History Principal Component Analysis in a Dynamic Factor Model with Weak Loadings. *Operations Research*, 74(4), 1770–1789. [doi:10.1287/opre.2024.1134](https://doi.org/10.1287/opre.2024.1134)

Bai, J., and Ng, S. (2002). Determining the Number of Factors in Approximate Factor Models. *Econometrica*, 70(1), 191–221. [doi:10.1111/1468-0262.00273](https://doi.org/10.1111/1468-0262.00273)

Bai, J., and Ng, S. (2023). Approximate Factor Models with Weaker Loadings. *Journal of Econometrics*, 235(2), 1893–1916. [doi:10.1016/j.jeconom.2023.01.027](https://doi.org/10.1016/j.jeconom.2023.01.027)

Barigozzi, M., and Trapani, L. (2020). Sequential Testing for Structural Stability in Approximate Factor Models. *Stochastic Processes and their Applications*, 130(8), 5149–5187. [doi:10.1016/j.spa.2020.03.003](https://doi.org/10.1016/j.spa.2020.03.003)

Barigozzi, M., Cho, H., and Trapani, L. (2026). Moving Sum Procedure for Multiple Change Point Detection in Large Factor Models. *Journal of Time Series Analysis*, 47(3), 450–464. [doi:10.1111/jtsa.70028](https://doi.org/10.1111/jtsa.70028)

Branco, R. R., Rubesam, A., and Zevallos, M. (2024). Forecasting Realized Volatility: Does Anything Beat Linear Models? *Journal of Empirical Finance*, 78, 101524. [doi:10.1016/j.jempfin.2024.101524](https://doi.org/10.1016/j.jempfin.2024.101524)

Breiman, L. (2001). Random Forests. *Machine Learning*, 45, 5–32. [doi:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)

Chen, T., and Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of KDD 2016*, 785–794. [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)

Corsi, F. (2009). A Simple Approximate Long-Memory Model of Realized Volatility. *Journal of Financial Econometrics*, 7(2), 174–196. [doi:10.1093/jjfinec/nbp001](https://doi.org/10.1093/jjfinec/nbp001)

Diebold, F. X., and Mariano, R. S. (1995). Comparing Predictive Accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263. [doi:10.1080/07350015.1995.10524599](https://doi.org/10.1080/07350015.1995.10524599)

Fama, E. F., and French, K. R. (1993). Common Risk Factors in the Returns on Stocks and Bonds. *Journal of Financial Economics*, 33(1), 3–56. [doi:10.1016/0304-405X(93)90023-5](https://doi.org/10.1016/0304-405X%2893%2990023-5)

French, K. R. (September 2026 archive vintage). *Data Library: 25 Portfolios Formed on Size and Book-to-Market (5 × 5), Daily*. https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html. Official input SHA256 stated in Section 3.

Friedman, J. H. (2001). Greedy Function Approximation: A Gradient Boosting Machine. *Annals of Statistics*, 29(5), 1189–1232. [doi:10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451)

Hansen, P. R., Lunde, A., and Nason, J. M. (2011). The Model Confidence Set. *Econometrica*, 79(2), 453–497. [doi:10.3982/ECTA5771](https://doi.org/10.3982/ECTA5771)

Kılıç, R. (2025; revised September 2026). Linear and Nonlinear Econometric Models versus Machine-Learning Models: Evidence from Realized-Volatility Forecasting. *Federal Reserve FEDS 2025-061r1*. [Federal Reserve FEDS working paper](https://www.federalreserve.gov/econres/feds/linear-and-nonlinear-econometric-models-against-machine-learning-models.htm)

Ledoit, O., and Wolf, M. (2004). A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices. *Journal of Multivariate Analysis*, 88(2), 365–411. [doi:10.1016/S0047-259X(03)00096-4](https://doi.org/10.1016/S0047-259X%2803%2900096-4)

Lundberg, S. M., and Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems*, 30, 4765–4774. [NeurIPS proceedings](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html)

Nakagawa, K., Kato, M., and Imamura, M. (2026). Subspace Regularized Principal Component Analysis Using Prior Exposure Information. *Finance Research Letters*, 108, 110416. [doi:10.1016/j.frl.2026.110416](https://doi.org/10.1016/j.frl.2026.110416)

Patton, A. J. (2011). Volatility Forecast Comparison Using Imperfect Volatility Proxies. *Journal of Econometrics*, 160(1), 246–256. [doi:10.1016/j.jeconom.2010.03.034](https://doi.org/10.1016/j.jeconom.2010.03.034)

Pelger, M., and Xiong, R. (2022). State-Varying Factor Models of Large Dimensions. *Journal of Business & Economic Statistics*, 40(3), 1315–1333. [doi:10.1080/07350015.2021.1927744](https://doi.org/10.1080/07350015.2021.1927744)

White, H. (2000). A Reality Check for Data Snooping. *Econometrica*, 68(5), 1097–1126. [doi:10.1111/1468-0262.00152](https://doi.org/10.1111/1468-0262.00152)

Yu, Y., Wang, T., and Samworth, R. J. (2015). A Useful Variant of the Davis–Kahan Theorem for Statisticians. *Biometrika*, 102(2), 315–323. [doi:10.1093/biomet/asv008](https://doi.org/10.1093/biomet/asv008)

---

**Research provenance and availability.** The eight-step research pipeline and its generated audit evidence underpin the numerical tables. The official French raw archive is identified by SHA256 and not redistributed. All 2026 labels were quarantined. Literature-access limitations require author verification before submission; this work is a working paper, not a refereed publication.