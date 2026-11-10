"""Trusted helpers for staging, reporting, and subprocess execution."""
from __future__ import annotations
import hashlib, json, os, subprocess, sys
from pathlib import Path

EXPECTED_SOURCE = '820936bd308756c3f66afbb211c9a2a929fed5f8fcf6253fc8a1dfbe2f7c7276'

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()

def need(ok,reason):
    if not ok: raise RuntimeError(reason)

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,default=str)+'\n',encoding='utf-8')

def paths(context):
    ctx=read(context)
    return {key:Path(value).expanduser().resolve() for key,value in ctx.items()}

def call(command,*,cwd,allow_exit=()):
    env=dict(os.environ)
    env.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
               PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(cwd)+os.pathsep+env.get('PYTHONPATH',''))
    print('  $',' '.join(map(str,command)),flush=True)
    proc=subprocess.run([str(x) for x in command],cwd=cwd,env=env,check=False)
    need(proc.returncode==0 or proc.returncode in allow_exit,
         f'Command failed, exit={proc.returncode}: '+str(command))
    return proc.returncode

def report_status(path,status):
    f=Path(path)
    need(f.is_file(),f'Missing scientific report: {f}')
    data=read(f)
    need(data.get('status')==status,f'Unexpected scientific report status: {f}: {data.get("status")}')
    return data
