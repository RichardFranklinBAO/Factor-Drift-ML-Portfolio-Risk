"""Verify externally obtained archived FF25 bytes; never permit 2026 outcome analysis."""
import hashlib,sys
from pathlib import Path
EXPECTED='820936bd308756c3f66afbb211c9a2a929fed5f8fcf6253fc8a1dfbe2f7c7276'
def main():
    if len(sys.argv)!=2: raise SystemExit('exact FF25 ZIP path is required')
    path=Path(sys.argv[1])
    if not path.is_file(): raise SystemExit('FF25 ZIP does not exist')
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=EXPECTED:raise SystemExit('Incorrect source vintage SHA256: '+digest)
    print('FF25 original archived source SHA256: PASS',digest)
if __name__=='__main__':main()
