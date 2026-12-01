"""Snapshot the typography-approved manuscript and immutable scientific inputs."""
from pathlib import Path
import hashlib,json,shutil,subprocess
from build_tables import HERE
OUT=HERE/'output/editorial_audit';before=OUT/'before'
if not before.exists():
    before.mkdir(parents=True)
    paths=[]
    for pattern in ('*.tex','*.bib','*.py','*.json'):paths+=list(HERE.glob(pattern))
    for name in ('figures','tables'):
        paths += [p for p in (HERE/name).iterdir() if p.suffix in ('.tex','.pdf','.svg')]
    paths += list((HERE/'output/pdf').glob('hstem_tifs_*.pdf'))
    for p in paths:
        q=before/p.relative_to(HERE);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
    data={p.relative_to(HERE).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
          for p in (HERE/'figure_data').iterdir() if p.is_file()}
    (OUT/'baseline.json').write_text(json.dumps(dict(commit=subprocess.check_output(
        ['git','rev-parse','HEAD'],cwd=HERE,text=True).strip(),data_sha256=data),indent=2)+'\n',encoding='utf-8')
    print('Editorial baseline and frozen-data hashes preserved.')
else:print('Existing editorial baseline preserved.')
