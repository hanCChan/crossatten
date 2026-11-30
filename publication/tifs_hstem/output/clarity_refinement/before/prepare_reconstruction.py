"""Archive the starting artwork and render the exact requested reference pages."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import requests
import fitz
from PIL import Image, ImageOps, ImageDraw

HERE = Path(__file__).resolve().parent
OUT = HERE / 'output/reconstruction'

def main():
    baseline = OUT / 'before'
    baseline.mkdir(parents=True, exist_ok=True)
    originals = [HERE/'main.tex', HERE/'draw_schematics.py',
                 HERE/'output/pdf/hstem_tifs_manuscript.pdf']
    originals += [HERE/'figures'/f'{s}.{ext}' for s in
                  ('identification_pipeline','matched_tokenizers') for ext in ('svg','pdf')]
    for p in originals:
        dst = baseline/p.name
        if not dst.exists(): shutil.copy2(p, dst)
    refs = OUT/'references'
    refs.mkdir(exist_ok=True)
    papers = [('transformer','1706.03762',[3,4]),
              ('cvt','2103.15808',[3]),('ma','2512.12070v1',[3,4,5,6,11])]
    manifest = []
    for name, identifier, pages in papers:
        url = f'https://arxiv.org/pdf/{identifier}'
        dst = refs/f'{name}.pdf'
        if not dst.exists():
            response=requests.get(url, timeout=60)
            response.raise_for_status()
            assert response.content.startswith(b'%PDF')
            dst.write_bytes(response.content)
        doc=fitz.open(dst)
        for page in pages:
            png=refs/f'{name}-p{page:02}.png'
            subprocess.run(['pdftoppm','-f',str(page),'-l',str(page),'-singlefile',
                            '-r','125','-png',str(dst),str(png.with_suffix(''))],check=True)
        manifest.append(dict(name=name,url=url,pages=pages,total_pages=len(doc),
                             sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))
    (refs/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    # Reference panels are kept at readable resolution and also in compact sheets.
    for label, names in [('architecture',['transformer-p03','transformer-p04','cvt-p03']),
                         ('ma-scenes',['ma-p03','ma-p04','ma-p05']),
                         ('ma-network-results',['ma-p06','ma-p11'])]:
        sheet=Image.new('RGB',(720*len(names),1040),'#eeeeee')
        draw=ImageDraw.Draw(sheet)
        for i,name in enumerate(names):
            im=Image.open(refs/f'{name}.png').convert('RGB')
            im.thumbnail((704,1000))
            sheet.paste(im,(720*i+(720-im.width)//2,30))
            draw.text((720*i+12,8),name,fill='black')
        sheet.save(refs/f'{label}.jpg',quality=90)
    doc=fitz.open(baseline/'hstem_tifs_manuscript.pdf')
    for i in range(len(doc)):
        doc[i].get_pixmap(matrix=fitz.Matrix(1.25,1.25)).save(baseline/f'page-{i+1:02}.png')
    print(json.dumps(manifest,indent=2))

if __name__=='__main__': main()
