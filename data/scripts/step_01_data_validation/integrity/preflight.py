"""Source-only privacy / scientific-method preflight (NOT full reproduction or license approval)."""
from __future__ import annotations
from pathlib import Path
import argparse,hashlib,json,zipfile
ROOT=Path(__file__).resolve().parents[1]
IGNORED={'.git','.venv','__pycache__','.pytest_cache','.mypy_cache','__MACOSX','.DS_Store'}
REF_DIR='reproducibility'

def check(root=ROOT, archive=None):
    root=Path(root)
    ref=json.loads((root/REF_DIR/'excluded_paths.json').read_text())
    blocked=set(ref['excluded_derived_paths'])
    assert len(blocked)==107 and len(ref['excluded_derived_paths'])==107
    allowed=set(json.loads((root/REF_DIR/'source_inventory.json').read_text())['included_paths'])
    if archive:
        with zipfile.ZipFile(archive) as z:
            if z.testzip():raise AssertionError('Corrupt release ZIP')
            actual=[]
            for entry in z.infolist():
                if entry.is_dir():continue
                path=Path(entry.filename)
                if path.is_absolute() or '..' in path.parts or len(path.parts)<2:raise AssertionError('Unsafe archive path')
                actual.append('/'.join(path.parts[1:]))
            if len(actual)!=len(set(actual)):raise AssertionError('Duplicate archive path')
            names=set(actual)
    else:
        names={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()
          and not any(t in IGNORED for t in p.relative_to(root).parts)
          and p.suffix not in ('.pyc','.pyo')}
    if leaked:=sorted(names & blocked):raise AssertionError('Source-derived research file included: '+repr(leaked[:6]))
    # All files listed in the release are reviewed, and no extras may silently enter the release.
    if extra:=sorted(names-allowed):raise AssertionError('Unexpected non-source or unapproved files: '+repr(extra[:8]))
    if absent:=sorted(allowed-names):raise AssertionError('Missing source files: '+repr(absent[:8]))
    for name in names:
        p=Path(name)
        if (p.parts[:2]==('data','raw') and name!='data/raw/.gitkeep') or p.suffix.lower() in ('.zip','.npy','.npz','.pem','.key') or p.name.startswith('.env'):
            raise AssertionError('Potential original data/private file in source: '+name)
    freeze=json.loads((root/'public_release/research_code_hashes.json').read_text())
    mismatches=[rel for rel,sha in freeze.items() if not (root/rel).is_file() or hashlib.sha256((root/rel).read_bytes()).hexdigest()!=sha]
    if mismatches:raise AssertionError('Scientific method source/config changed: '+repr(mismatches[:8]))
    required={'README.md','requirements.txt','run_pipeline.py',
     'paper/working_paper.md','paper/supplementary_appendix.md',
     'reproducibility/scientific_output_sha256.json','public_release/scientific_reference_results.json'}
    if missing:=sorted(required-names):raise AssertionError('Mandatory research file missing: '+repr(missing))
    return {'status':'PASS','source_files':len(names),'excluded_derived_paths':len(blocked),'method_sha256_checks':len(freeze),
      'scope':'source inventory / freeze / privacy only; NOT complete reconstruction or rights approval'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--zip',type=Path);p.add_argument('--source',type=Path)
    args=p.parse_args()
    if args.source:
        from .source_check import EXPECTED
        candidate=args.source.expanduser()
        if not candidate.is_file() or hashlib.sha256(candidate.read_bytes()).hexdigest()!=EXPECTED:
            raise AssertionError('FF25 source ZIP missing or different vintage')
    print(json.dumps(check(archive=args.zip),indent=2))
if __name__=='__main__':main()
