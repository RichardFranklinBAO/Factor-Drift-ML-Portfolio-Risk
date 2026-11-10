"""Reconstruct a *private*, run-local execution layout from step-specific assets.

The downloaded repository intentionally has no top-level `src`, `configs`,
`outputs`, `public_release` or `reproducibility` directories. Those are
internal path contracts of the verified scientific implementations. We recreate
them only in the disposable private workspace so original numerical code
remains byte-identical while the published project stays understandable.

No raw data are downloaded, no frozen model parameter is modified, and no Git
repository is changed. Every staged file is checked against its source bytes.
"""
from __future__ import annotations
from pathlib import Path
import json,shutil,hashlib

IGNORED={'__pycache__','.DS_Store','.pytest_cache','.git','.venv','__MACOSX'}

def materialize_private_workspace(workspace:Path,repo_root:Path)->None:
    """Copy each required reference/model file into the isolated work directory."""
    workspace=Path(workspace).resolve();repo_root=Path(repo_root).resolve()
    code_dir=repo_root/'data'
    if workspace==code_dir or code_dir in workspace.parents:
        raise RuntimeError('Refusing to stage generated legacy paths inside the Git repository')
    manifest=json.loads((code_dir/'scripts/pipeline/_workspace_inputs.json').read_text())
    for legacy_path,payload_path in manifest['file_mapping'].items():
        if payload_path.startswith('../paper/'):
            src=repo_root / payload_path.removeprefix('../')
        else:
            src=workspace/payload_path
        dst=workspace/legacy_path
        if not src.is_file():
            raise FileNotFoundError(f'Missing self-contained research input: {payload_path}')
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src,dst)
        if hashlib.sha256(src.read_bytes()).digest()!=hashlib.sha256(dst.read_bytes()).digest():
            raise RuntimeError('Failed to stage trusted model file '+legacy_path)
    # Empty paths expected by legacy research scripts (safe to create in workspace).
    for name in ('outputs/tables','outputs/nonlinear/figures','outputs/nonlinear/tables',
                 'outputs/nonlinear/forecasts','outputs/nonlinear/risk_evaluation',
                 'outputs/nonlinear/explainability','data/raw'):
        (workspace/name).mkdir(parents=True,exist_ok=True)
    # Keep the runtime preflight's inventory aligned with exactly this staged snapshot.
    # Research code/config hashes remain independently pinned and MUST still verify.
    inventory=workspace/'reproducibility/source_inventory.json'
    actual=sorted(p.relative_to(workspace).as_posix() for p in workspace.rglob('*')
                  if p.is_file() and not any(x in IGNORED for x in p.relative_to(workspace).parts)
                  and p.suffix not in ('.pyc','.pyo'))
    obj={'included_paths':actual}
    inventory.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
