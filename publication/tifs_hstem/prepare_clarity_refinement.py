"""Preserve the accepted layout before the typography-only refinement."""
from pathlib import Path
import hashlib,json,shutil,subprocess
from build_tables import HERE

OUT=HERE/'output/clarity_refinement'
before=OUT/'before'
if not before.exists():
    before.mkdir(parents=True)
    paths=list(HERE.glob('*.py'))+list(HERE.glob('*.tex'))+list(HERE.glob('*.json'))
    paths+=list((HERE/'figures').glob('*.pdf'))+list((HERE/'figures').glob('*.svg'))
    paths+=list((HERE/'tables').glob('*.tex'))
    paths+=[HERE/'output/pdf'/n for n in ('hstem_tifs_manuscript.pdf','hstem_tifs_supplement.pdf')]
    for p in paths:
        q=before/p.relative_to(HERE);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
    hashes={p.relative_to(HERE).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (HERE/'figure_data').iterdir() if p.is_file()}
    (OUT/'baseline.json').write_text(json.dumps(dict(
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE,text=True).strip(),
        frozen_data_sha256=hashes),indent=2)+'\n',encoding='utf-8')
    delivery=Path('D:/crossatten/outputs')
    for name in ('HStem_TIFS_Overleaf.zip','HStem_TIFS_Figures_Redesigned.zip','HStem_TIFS_Redesigned.pdf'):
        p=delivery/name;q=p.with_name(p.stem+'_before_clarity'+p.suffix)
        if p.exists() and not q.exists():shutil.copy2(p,q)
    print('Preserved the current nine-figure manuscript, sources, and frozen-data hashes.')
else:
    print('Existing clarity baseline preserved.')
