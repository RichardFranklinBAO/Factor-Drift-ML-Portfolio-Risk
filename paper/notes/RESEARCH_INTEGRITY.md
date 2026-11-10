# Research Integrity & Evidence Claims — baseline factor-drift manuscript

The title *When Is Factor Drift Informative?* refers to a **conditional empirical covariance-forecasting question**, not to an economically identified factor premium, a new causal test or a validated trading alpha.

## Supported directly by archived computations

- Official FF25 daily data: input SHA, 25 series, frozen sample dates and no missing in analysis slice.
- Past-only 250 vs 1,500-day PCA projector distance, frozen validation cutoff, seven alert months in four contiguous runs.
- Nine matched full-matrix Gaussian scores; Gated Switch does **not** beat Ledoit–Wolf or long PCA+EWMA40 on the primary score.
- March 2020 score decomposition (+2,478.922 gated-minus-long; quadratic +2,513.062, logdet -34.140); this is a mathematical identity, not economic mechanism identification.
- Three distinct evaluation targets: whole-matrix accuracy, fixed-EW variance forecasting and model-specific constrained GMVP realized risk. Rankings vary with the target.
- Simulations detect strong imposed 60°/70° rotations while showing pathwise false alarms under repeated monitoring.

## Explicit limitations

1. Seven alert months are only four runs of correlated monitoring decisions, not seven independent identified breaks. March 2020 contributes 95.5273% of **net signed** incremental primary loss.
2. Near-zero eigengaps, volatility changes, noisy exposure estimation, economic structural drift, and model error can be observationally confounded. The 2020 decomposition is descriptive.
3. A 95th historical percentile is not a 5% sequential type-I error guarantee. No demonstration of power for small/gradual real changes.
4. The 3/6/12-month paired block-bootstrap comparisons and yearly rank updates were considered after 2018–2025 results were inspected; not untouched confirmatory statistics, formal causal inference or fully corrected multiple comparisons.
5. The bootstrap fixes previously estimated covariance paths and realized portfolios; it does not propagate model refitting or model-selection uncertainty.
6. French's style portfolios are *constructed research return series*. The GMVP is a hypothetical long-only 15%-at-rebalance optimization; within-month weights drift and modeled 0/10/25 bps costs are not verified execution prices.
7. Anderson–Kim–Ryu and Nakagawa–Kato–Imamura comparisons are disclosed adaptations, not paper-exact empirical or theoretical replications. High-level break monitoring, state-varying factor estimation and eigenspace error inference predate this research.
8. This project does not claim new priced factor risk premia, a superior estimator or expected-return alpha.

## Applicant integrity

The published author field and research summary must accurately reflect who conceived, implemented, audited and interpreted the work. AI-assisted implementation/editing occurred in the research workflow; do not claim unaided coding or analytic work that cannot be supported by the applicant's own records. Follow the destination institution's rules before submission. Completing code tests is evidence of computation, not of authorship or understanding. No public release has taken place in this step.
