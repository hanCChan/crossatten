"""Check frozen-source integrity, tables, citations, and genuine vector exports."""
import hashlib,json,re,subprocess
from pathlib import Path
import fitz
from PIL import Image,ImageOps
from prepare_data import PAPER,ROOT,read

def main():
 manifest=json.loads((PAPER/'data/INPUT_MANIFEST.json').read_text())
 for name,item in manifest['inputs'].items():
  assert hashlib.sha256((PAPER/'data'/name).read_bytes()).hexdigest()==item['sha256'],name
  assert hashlib.sha256((ROOT/item['source']).read_bytes()).hexdigest()==item['sha256'],name
 results=read(PAPER/'data/final_results.csv')
 assert len(results)==71
 assert sum(r['missing_weights_disclosed'].lower()=='true' for r in results)==16
 methodtables=list((PAPER/'tables').glob('all_methods_*.tex'))
 assert len(methodtables)==6
 assert sum(p.read_text().count('^{\\dagger}') for p in methodtables)==16
 assert sum(sum(' & ' in line for line in p.read_text().splitlines())-1 for p in methodtables)==71
 report=dict(source_files=len(manifest['inputs']),source_hashes_match=True,result_rows=71,missing_weight_rows=16,
  new_training_runs=0,new_model_inference_runs=0,figures={},documents={})
 for p in sorted((PAPER/'figures').glob('fig*.pdf')):
  doc=fitz.open(p);assert len(doc)==1
  page=doc[0];assert not page.get_images(full=True),p.name
  svg=PAPER/'figure_sources'/(p.stem+'.svg');assert svg.exists() and '<image' not in svg.read_text(encoding='utf-8')
  width=page.rect.width/72;assert min(abs(width-w) for w in (3.5,7.16))<.01
  fonts=subprocess.check_output(['pdffonts',str(p)],text=True)
  fontrows=[re.search(r'\s+(yes|no)\s+(yes|no)\s+(yes|no)\s+\d+\s+\d+\s*$',line) for line in fonts.splitlines()[2:]]
  assert fontrows and all(r and r.group(1)=='yes' for r in fontrows),(p.name,fonts)
  assert 'Type 3' not in fonts,p.name
  sizes=[span['size'] for block in page.get_text('dict')['blocks'] if block['type']==0 for line in block['lines'] for span in line['spans'] if span['text'].strip()]
  preview=PAPER/'review/previews'/(p.stem+'.png');assert preview.exists()
  ImageOps.grayscale(Image.open(preview)).save(PAPER/'review/previews'/(p.stem+'_gray.png'))
  report['figures'][p.name]=dict(width_inches=round(width,3),height_inches=round(page.rect.height/72,3),raster_images=0,fonts_embedded=True,min_text_pt=round(min(sizes),2),max_text_pt=round(max(sizes),2),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
 assert len(report['figures'])==7
 for name in ['main','supplement']:
  source=(PAPER/(name+'.tex')).read_text(encoding='utf-8');log=(PAPER/'output'/(name+'.log')).read_text(encoding='utf-8',errors='replace')
  for pattern in [r'Overfull \\[hv]box',r'LaTeX Warning:.*undefined',r'There were undefined',r'Citation .*undefined',r'Label.*multiply defined']:
   assert not re.search(pattern,log,re.I), (name,pattern)
  assert r'\usepackage{geometry}' not in source and not re.search(r'\\vspace\{\s*-',source)
  doc=fitz.open(PAPER/'output'/(name+'.pdf'));body='\n'.join(page.get_text() for page in doc)
  assert '\ufffd' not in body and '??' not in body,name
  assert not any(page.get_images(full=True) for page in doc),name
  fonttext=subprocess.check_output(['pdffonts',str(PAPER/'output'/(name+'.pdf'))],text=True)
  assert 'Type 3' not in fonttext,name
  for line in fonttext.splitlines()[2:]:
   match=re.search(r'\s+(yes|no)\s+(yes|no)\s+(yes|no)\s+\d+\s+\d+\s*$',line)
   assert match and match.group(1)=='yes',(name,line)
  assert 'Codex' in body
  citations=re.findall(r'\\bibitem\{([^}]+)\}',(PAPER/'output'/(name+'.bbl')).read_text(encoding='utf-8'))
  report['documents'][name]=dict(pages=len(doc),fonts_embedded=True,raster_images=0,unresolved_references=False,bibliography_entries=len(citations),sha256=hashlib.sha256((PAPER/'output'/(name+'.pdf')).read_bytes()).hexdigest())
 abstract=re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}',(PAPER/'main.tex').read_text(),re.S).group(1)
 report['abstract_words']=len(abstract.split());assert 100<=report['abstract_words']<=200
 (PAPER/'review/ARTIFACT_QA.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(dict(sources=report['source_files'],figures=7,results=71,abstract_words=report['abstract_words'],pages={k:v['pages'] for k,v in report['documents'].items()})))
if __name__=='__main__':main()
