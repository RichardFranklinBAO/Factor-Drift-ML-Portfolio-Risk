"""Stage-1 reproducible pipeline. Run from project root: python -m scripts.run_all."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

from src.data.load_french import download_official, parse_official_zip, RAW_NAME, OFFICIAL_URL
from src.data.validate import audit_data, require_pass, save_audit
from src.eval.walk_forward import EvalConfig, evaluate_months, tune_shared_k, summarize_oos

ROOT = Path(__file__).resolve().parents[3]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, help="Official ZIP downloaded manually; default tries official URL")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    output = args.output
    reports, tables = output / "reports", output / "tables"
    reports.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    raw_path = args.zip or (ROOT / "data" / "raw" / RAW_NAME)
    if not raw_path.exists():
        print("Downloading official FF25 daily value-weighted ZIP...", flush=True)
        try:
            download_official(raw_path)
        except Exception as err:
            (reports / "download_failure.txt").write_text(str(err) + "\n")
            (reports / "data_qa.json").write_text(json.dumps({
                "status": "NOT_RUN_OFFICIAL_DOWNLOAD_BLOCKED",
                "official_url": OFFICIAL_URL,
                "zip_sha256": None,
                "missing_cells_sample": None,
                "full_first": None,
                "full_last": None,
                "sample_start_requested": "2000-01-01",
                "sample_end_requested": "2025-12-31",
                "reason": str(err),
                "warning": "Cannot claim official data QA/Gate A or a real OOS test without the source ZIP"
            }, indent=2) + "\n")
            print(f"DATA GATE A BLOCKED: {err}", file=sys.stderr)
            return 2
    panel, meta = parse_official_zip(raw_path)
    cfg = EvalConfig()
    qa = audit_data(panel, meta, "2000-01-01", "2025-12-31")
    save_audit(qa, reports / "data_qa.json")
    require_pass(qa)
    sample = panel.loc["2000-01-01":"2025-12-31"].copy()
    # Freeze rules before opening test: tune with data <= validation_end only.
    frozen_k, tuning = tune_shared_k(sample.loc[:cfg.validation_end], cfg)
    tuning.to_csv(tables / "validation_k_tuning.csv", index=False)
    (reports / "frozen_k.json").write_text(json.dumps({
        "chosen_k": frozen_k, "only_data_through": cfg.validation_end,
        "tuning_objective": "average Gaussian loss, short+long PCA", "candidate_k": list(cfg.candidate_k),
        "test_never_used_for_tuning": True
    }, indent=2) + "\n")
    test_months = evaluate_months(sample, start=cfg.test_start, end=cfg.test_end,
                                  k=frozen_k, config=cfg)
    test_months.to_csv(tables / "monthly_oos_detail.csv", index=False)
    summary = summarize_oos(test_months, cfg)
    summary.to_csv(tables / "baseline_oos.csv", index=False)
    print("DATA GATE A PASS | TEST BASELINES GENERATED")
    print(f"Source ZIP SHA256: {meta['zip_sha256']}; common PCA k frozen from validation: {frozen_k}")
    print(summary[summary.scope == "full_2018_2025"].to_string(index=False))
    print(f"Outputs: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
