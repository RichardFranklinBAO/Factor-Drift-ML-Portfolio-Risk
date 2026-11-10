# Internal implementation support

These files are used automatically by the step runner. Most readers can focus on `../README.md`, `../run.py`, and `../methods/` first.

- `check_*.py`: numerical integrity and input consistency checks.
- `reference_inputs/`: small fixed references required by the computational workflow; the original external FF25 ZIP is not included.
- `integrity/`: fixed source and provenance checks used by Step 01.

These checks are **not** a separate set of models and do not use the 2018–2025 evaluation outcomes to retune parameters. They guard against silent mismatches and unreliable outputs. Do not delete them without changing the calling pipeline and revalidating results.
