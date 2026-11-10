#!/usr/bin/env python3
"""Single entry point for the eight-step independent finance research pipeline.

Run from the cloned repository directory:
    python data/run_pipeline.py --plan
    python data/run_pipeline.py --source ~/Downloads/25_Portfolios_5x5_Daily_CSV.zip

The original archive is required and is checked before any computation.
All generated full-resolution research data remain outside the repository.
"""
from __future__ import annotations
import sys
from scripts.pipeline.runner import run_main

if __name__ == '__main__':
    try:
        raise SystemExit(run_main())
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        print(f'Cannot start research pipeline: {exc}', file=sys.stderr)
        raise SystemExit(1) from None
