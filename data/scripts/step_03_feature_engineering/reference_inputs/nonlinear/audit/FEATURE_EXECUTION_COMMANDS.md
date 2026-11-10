# FEATURE executable command log

Run from repository root; exact FF25 input is a separate, user-supplied frozen official ZIP.

```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m src.nonlinear.build_panel --zip /path/to/25_Portfolios_5x5_Daily_CSV.zip
FF25_ZIP=/path/to/25_Portfolios_5x5_Daily_CSV.zip OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider
```

Output `FEATURE_PYTEST_FULL.log`: `91 passed in 6.05s`. `FEATURE_REBUILD.log` and `FEATURE_PANEL_QA.json` contain the exact data builder output, reconciling 7,800 rows and 240 frozen PCA dates.

**Original paper audits were run on an extracted disposable DATA copy** to avoid writeback into frozen existing reports:

```bash
python -m scripts.audit_paper
python -m scripts.audit_v11_submission
```

Both **PASS**; see `FEATURE_AUDIT_PAPER_DISPOSABLE.log` and `FEATURE_AUDIT_V11_DISPOSABLE.log`. We did not execute the full original Stage 1–4 recomputation under FEATURE, and make no claim of a full-run zero exit code this turn.

**Admitted first FEATURE unit-test failure:** a synthetic “poisoned future” multiplied daily returns by 100, inadvertently violating the builder's valid simple-return bound (-100%). The synthetic perturbation was reduced to 5×, remaining economically valid for this synthetic test; rerun finished `20/20` FEATURE and `91/91` combined. No empirical model/result/threshold was changed.
