"""Check that Git preserves frozen export bytes and stages only the new paper."""
import hashlib,json,subprocess
from pathlib import Path
PAPER=Path(__file__).resolve().parents[1];ROOT=PAPER.parents[1]
manifest=json.loads((PAPER/'data/INPUT_MANIFEST.json').read_text())
for name,item in manifest['inputs'].items():
 path='publication/tmc_hstem/data/'+name
 raw=subprocess.check_output(['git','show',':'+path],cwd=ROOT)
 assert hashlib.sha256(raw).hexdigest()==item['sha256'],name
names=subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines()
assert names and all(n.startswith('publication/tmc_hstem/') for n in names)
result=subprocess.run(['git','diff','--cached','--check'],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
assert result.returncode==0,result.stdout[:2000]+result.stderr[:1000]
print(f'Staged inputs: {len(manifest["inputs"])} byte-identical frozen exports; scope: {len(names)} new paper files; diff check PASS.')
