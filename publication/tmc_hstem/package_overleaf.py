"""Build a self-contained Overleaf ZIP and optionally test it in a fresh directory."""
import argparse,hashlib,json,subprocess,sys,tempfile,zipfile
from pathlib import Path
PAPER=Path(__file__).resolve().parent
NAME='HSTEM_TMC_OVERLEAF_20261211.zip'
def included(path):
 rel=path.relative_to(PAPER)
 if '__pycache__' in rel.parts or rel.suffix in ('.aux','.log','.out','.blg','.pyc','.zip'):return False
 if rel.parts[0]=='output':return path.name in ('main.pdf','supplement.pdf')
 if rel.parts[:2]==('review','rendered'):return False
 if rel.parts[0]=='review' and (path.name.startswith(('main-','supplement-')) or path.name.endswith(('_english.txt','_build.txt')) or path.name=='VALE_STDERR.txt'):return False
 if path.name in ('PACKAGE_SHA256.txt','OVERLEAF_TEST.json'):return False
 return True
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--test',action='store_true');args=parser.parse_args()
 destination=PAPER/'output'/NAME
 paths=sorted(p for p in PAPER.rglob('*') if p.is_file() and included(p))
 with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
  for p in paths:z.write(p,p.relative_to(PAPER).as_posix())
 with zipfile.ZipFile(destination) as z:
  assert z.testzip() is None
  assert all(name in z.namelist() for name in ['main.tex','supplement.tex','IEEEtran.cls','IEEEtran.bst','references.bib','output/main.pdf','output/supplement.pdf'])
 digest=hashlib.sha256(destination.read_bytes()).hexdigest()
 (PAPER/'output/PACKAGE_SHA256.txt').write_text(digest+'  '+NAME+'\n')
 print(f'ZIP: {len(paths)} files, {destination.stat().st_size:,} bytes, SHA256 {digest}')
 if args.test:
  import pymupdf
  tmp=Path(tempfile.mkdtemp(prefix='hstem-overleaf-'))
  with zipfile.ZipFile(destination) as z:z.extractall(tmp)
  result=subprocess.run([sys.executable,str(tmp/'build.py')],cwd=tmp,capture_output=True,text=True,encoding='utf-8',errors='replace')
  assert result.returncode==0,result.stdout[-5000:]+result.stderr
  checks={}
  for name in ['main','supplement']:
   original=pymupdf.open(PAPER/'output'/(name+'.pdf'));rebuilt=pymupdf.open(tmp/'output'/(name+'.pdf'))
   assert len(original)==len(rebuilt)
   assert [p.get_text() for p in original]==[p.get_text() for p in rebuilt],name
   checks[name]=dict(pages=len(rebuilt),extracted_text_identical=True)
  (PAPER/'review/OVERLEAF_TEST.json').write_text(json.dumps(dict(status='PASS',zip_sha256=digest,fresh_directory=str(tmp),documents=checks),indent=2)+'\n')
  print('Fresh extracted-project compilation PASS; both documents match text and page count.')
if __name__=='__main__':main()
