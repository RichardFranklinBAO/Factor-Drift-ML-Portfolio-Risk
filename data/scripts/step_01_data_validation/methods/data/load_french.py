"""Official Kenneth French FF25 value-weighted daily ZIP loader.

The only accepted main-data source is the original official ZIP or a local copy
whose provenance is recorded. No unofficial mirror is silently substituted.
"""
from __future__ import annotations

import csv
import hashlib
import io
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

OFFICIAL_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/"
    "ftp/25_Portfolios_5x5_Daily_CSV.zip"
)
RAW_NAME = "25_Portfolios_5x5_Daily_CSV.zip"
MISSING_SENTINELS = (-99.99, -999.0, -999.99)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download_official(destination: Path, *, timeout: int = 45, overwrite: bool = False) -> Path:
    destination = Path(destination)
    if destination.exists() and not overwrite:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(OFFICIAL_URL, headers={"User-Agent": "Mozilla/5.0 (academic research; FF25 data)"})
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read()
    except Exception as exc:
        raise RuntimeError(
            "Cannot download Kenneth French OFFICIAL ZIP. Download 'CSV' for "
            "'25 Portfolios Formed on Size and Book-to-Market (5 x 5) [Daily]' "
            "at the official Data Library, then pass --zip /path/to/file.zip. "
            f"Original error: {exc}"
        ) from exc
    if not zipfile.is_zipfile(io.BytesIO(body)):
        raise ValueError("Official URL did not return a valid ZIP archive")
    destination.write_bytes(body)
    return destination


def parse_official_zip(path: Path) -> tuple[pd.DataFrame, dict]:
    """Parse first **value-weighted daily** 25-column block, units % -> decimal.

    Recognizes section headers, never silently takes equal-weighted returns or a
    monthly table. Invalid return markers become NaN for explicit QA rejection.
    """
    path = Path(path)
    raw = path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".csv") and not n.startswith("__MACOSX")]
        if len(names) != 1:
            raise ValueError(f"Expected exactly one CSV member, found {names}")
        name = names[0]
        member_bytes = zf.read(name)
    # French CSV is principally ASCII; latin-1 allows occasional 8-bit characters.
    content = member_bytes.decode("utf-8-sig", errors="replace")
    lines = content.splitlines()
    marker = re.compile(r"average\s+value\s+weighted\s+returns\s*--?\s*daily", re.I)
    start_idx = next((i for i, s in enumerate(lines) if marker.search(s)), None)
    if start_idx is None:
        raise ValueError("Value-weighted DAILY section label not found; unexpected file structure")
    header_idx = None
    for i in range(start_idx + 1, min(start_idx + 12, len(lines))):
        fields = next(csv.reader([lines[i]]))
        if len(fields) == 26 and not fields[0].strip():
            header_idx = i
            break
    if header_idx is None:
        raise ValueError("FF25 25-column header missing after value-weighted daily marker")
    headers = [x.strip() for x in next(csv.reader([lines[header_idx]]))[1:]]
    if len(headers) != 25 or len(set(headers)) != 25:
        raise ValueError("FF25 headers are not 25 distinct names")
    dates: list[str] = []
    vals: list[list[float]] = []
    for line in lines[header_idx + 1:]:
        fields = next(csv.reader([line]))
        if not fields or not re.fullmatch(r"\s*\d{8}\s*", fields[0]):
            if dates:
                break
            continue
        if len(fields) != 26:
            raise ValueError(f"Daily row has {len(fields)} fields, expected 26: {line[:95]}")
        dates.append(fields[0].strip())
        row = []
        for cell in fields[1:]:
            v = float(cell.strip()) if cell.strip() else float("nan")
            if v in MISSING_SENTINELS:
                v = float("nan")
            row.append(v / 100.0)  # Official CSV daily values are PERCENT, not decimals.
        vals.append(row)
    if not dates:
        raise ValueError("No value-weighted YYYYMMDD daily return rows found")
    df = pd.DataFrame(vals, index=pd.DatetimeIndex(pd.to_datetime(dates, format="%Y%m%d", errors="raise"), name="date"), columns=headers, dtype=float)
    meta = {
        "official_url": OFFICIAL_URL,
        "source_path": str(path.resolve()),
        "retrieved_or_provided_at_utc": datetime.now(timezone.utc).isoformat(),
        "zip_sha256": sha256_bytes(raw),
        "csv_member": name,
        "csv_member_sha256": sha256_bytes(member_bytes),
        "source_section": "Average Value Weighted Returns -- Daily",
        "raw_return_unit": "percent",
        "model_return_unit": "decimal",
        "missing_sentinels_percent": list(MISSING_SENTINELS),
        "note": "Original ZIP retained locally; provenance is not proof of equivalence to a remote live file if passed --zip.",
    }
    return df, meta
