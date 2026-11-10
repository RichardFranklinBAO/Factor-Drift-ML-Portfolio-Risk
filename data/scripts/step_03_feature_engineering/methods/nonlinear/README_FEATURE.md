# FEATURE only — strictly as-of FF25 monthly panel

```
python -m src.nonlinear.build_panel --zip /path/to/25_Portfolios_5x5_Daily_CSV.zip
python -m pytest -q tests/nonlinear
```

The loader verifies the exact frozen ZIP SHA256, restricts the research interval to 1994–2025 **before reading return values for feature/label engineering**, and publishes **no 2026 target observations**. FEATURE writes only a descriptive panel, equal-row A/B feature views, calendar split metadata and QA. Use `src/nonlinear/features.py` constants for identical Ridge-FullA/XGB-A predictors in later authorized model steps. No model, scaler, imputer or threshold is fit here.

`label_available_at` equals the last target-month trading date under an **idealized archive-based completed-month-close assumption**. The actual historical French return archive release lag/vintage has not been established; these are not verified live-tradable point-in-time features.
