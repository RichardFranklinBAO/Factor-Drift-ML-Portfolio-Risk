"""Explicit RELEASE.3 public-source EXPLAIN gate, without private RISK/EXPLAIN archives.

All 88 excluded LINEAR-RISK scientific outputs must equal independently approved SHA256;
EXPLAIN outputs do not yet exist when this is called. Annual fitting times are
checked against exact normalized scientific fields, never silently skipped.
Historical EXPLAIN and RELEASE.1 strict modes remain available and unchanged.
"""
from pathlib import Path
import hashlib,json,csv
ROOT=Path(__file__).resolve().parents[1]
SOURCE_SHA='820936bd308756c3f66afbb211c9a2a929fed5f8fcf6253fc8a1dfbe2f7c7276'
def sha(path):
    p=Path(path)
    if not p.is_file(): raise ValueError(f'Expected research output missing: {p}')
    return hashlib.sha256(p.read_bytes()).hexdigest()
def check(root:Path,raw_zip:Path):
    root=Path(root)
    if sha(raw_zip)!=SOURCE_SHA:raise ValueError('Frozen FF25 vintage mismatch')
    refs=json.loads((root/'reproducibility/scientific_output_sha256.json').read_text())
    assert refs['source_master_archive_sha256']=='8c5a8c09c9aebd930b7cc13cfcd21838ed67b9f2849dcec49f4cb8013a410540'
    checked=0
    for rel,expected in refs['excluded_scientific_file_sha256'].items():
        if rel.startswith('outputs/nonlinear/explainability/'): continue
        if sha(root/rel)!=expected:raise ValueError(f'Unapproved regenerated scientific data: {rel}')
        checked+=1
    # Compare annual fitting logs minus one known nondeterministic elapsed-time field.
    from public_release.science_verify import normalized_log,logical_hash
    for rel,expected in refs['runtime_logs_without_fit_seconds'].items():
        obj=normalized_log(root/rel)
        if logical_hash(obj)!=expected:raise ValueError(f'Annual research training fields changed: {rel}')
    assert checked==88,f'Unexpected pre-EXPLAIN evidence coverage: {checked}'
    return {'mode':'FROZEN_PUBLIC_SOURCE_REBUILD','strict_outputs':checked,'runtime_only_logs':3,'source_sha256':SOURCE_SHA}
