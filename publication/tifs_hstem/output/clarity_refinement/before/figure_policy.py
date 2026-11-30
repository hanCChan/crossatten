"""Respect authors' explicitly approved external vector artwork."""
from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent

def can_generate(stem):
    path=HERE/'approved_figures.json'
    if not path.exists():return True
    r=json.loads(path.read_text(encoding='utf-8')).get('figures',{}).get(stem)
    if not r or r.get('allow_regeneration',True):return True
    if r.get('author_approval')!='confirmed':raise ValueError(f'{stem}: locked artwork has no recorded author confirmation')
    for ext in ('svg','pdf'):
        p=HERE/r[ext]['path'];actual=hashlib.sha256(p.read_bytes()).hexdigest()
        if actual!=r[ext]['sha256']:raise ValueError(f'{stem}: approved {ext} hash mismatch; refusing to overwrite')
    print(f'Preserving author-approved artwork: {stem}',flush=True)
    return False
