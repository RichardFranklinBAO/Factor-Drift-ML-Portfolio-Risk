# Scientific and Mathematical Consistency Review

**Scope:** current research manuscript, model specifications, and aggregate results from the documented Mac execution. This audit is **not** a formal proof that all algorithms, assumptions or equations are error-free, nor an external reproduction.

## Checks passed on supplied Mac results

- The supervised target is the next complete month average of daily squared decimal returns, a positive **second-moment proxy**, not intraday realized variance or mean-centered conditional variance.
- QLIKE is implemented as `log(vhat) + y/vhat`, equally weighted across 25 portfolios and then 96 months; its comparison applies to the specified second-moment target.
- The multivariate score is a **zero-mean Gaussian quasi-score** without model-independent constants: `logdet(Sigma) + r.T @ solve(Sigma, r)`. It is computed with Cholesky solves; full-sample scores equal their daily totals divided by 2,011, to machine precision.
- The shared-correlation bridge `Sigma = diag(sqrt(vhat)) R diag(sqrt(vhat))` is SPD when `vhat>0` and `R` is SPD. The predicted diagonal is `vhat`. It is not a separately estimated conditional mean-adjusted covariance.
- The report contains 12 marginal models, 14 full-covariance models, 96 monthly evaluations and 2,011 common days. The GMVP cost sweep has 14 models at each of 0, 10 and 25 bps.
- All seven nonpositive raw variance predictions are preserved: 3 Ridge-FullA in 2020-06, 1 XGB-A in 2022-10, 3 XGB-A in 2023-04. All use the fixed 1e-10 floor.
- Gaussian event decomposition verifies `logdet sum + quadratic sum = total loss` to within 1.2e-7 absolute on sums as large as 9.6e8.
- All 27 block-bootstrap intervals are computed on fixed predictions; they are **exploratory conditional-on-path intervals**, without model refitting or multiple-comparison control.
- The PCA factor gate triggers in seven months in four clusters, and March 2020 accounts for 95.5273% of its **signed net** full-period extra Gaussian loss, not all positive or absolute losses.
- The TreeSHAP strict absolute 1e-10 screen has exceptions; the documented float32 backward-error allowance is separate and must not be represented as passing the stricter threshold.

## Reference, figure, and mathematical consistency checks

1. DOI for Barigozzi & Trapani (2020) is complete and linked (`10.1016/j.spa.2020.03.003`).
2. Lundberg & Lee (2017), the foundational SHAP reference, is included in the text and bibliography.
3. The anomalous month Figure 3 was regenerated directly from the seven observed events and has no legacy platform comparison title.
4. Manuscript clarifies the zero-mean quasi-scoring / second-moment versus covariance distinction.
5. The current `paper/` contains both a main PDF/Markdown and an appendix PDF/Markdown, matching current figures and aggregate tables.
6. Step 08 exports only current-run results and figures; it does not emit obsolete run-vs-run comparison plots.

## Claims not established by these checks

- A formal independent proof of every estimator and optimizer implementation.
- Point-in-time availability of all Kenneth French returns as they could have been downloaded at each historical decision date.
- A fully isolated prospective out-of-sample experiment: 2018–2025 outcomes were observed during research development.
- Causal interpretation of factor shocks or SHAP features.
- Investability of the FF25 style portfolios, implementable alpha, or robustness to real trading frictions beyond the stylized costs.
- Cross-machine bitwise numerical identity of XGBoost or SHAP outputs.
- Completion of third-party copyright/redistribution and authorship/AI-use disclosures.

**Assessment:** internal arithmetic and source checks support continued review of this **independent, exploratory research project**. Public release or journal submission needs additional author, rights, and independent-scientific checks.
