"""Check package manifests and build a new reference list only when explicitly requested."""
import hashlib,sys
from pathlib import Path
if sys.argv[1:]!=['--record']: raise SystemExit('Use sha256sum -c SHA256SUMS to verify')
paths=sorted(p for p in Path('.').rglob('*') if p.is_file() and not any(x.startswith('.') or x=='__pycache__' for x in p.parts) and p.name!='SHA256SUMS' and p.suffix not in ('.aux','.out','.log','.spl','.buildlog'))
Path('SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.as_posix()+'\n' for p in paths))
