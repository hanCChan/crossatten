"""Archive the actual working baseline and render accessible primary references."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,json,shutil,subprocess
import requests
import pymupdf as fitz
from PIL import Image,ImageDraw

HERE=Path(__file__).resolve().parent
OUT=HERE/'output/final_redesign'

def main():
    before=OUT/'before';before.mkdir(parents=True,exist_ok=True)
    for p in list(HERE.glob('*.py'))+list(HERE.glob('*.tex'))+list(HERE.glob('*.json')):
        dest=before/p.name
        if not dest.exists():shutil.copy2(p,dest)
    for folder in ('figures','tables','figure_data'):
        for p in (HERE/folder).iterdir():
            if p.is_file():
                dest=before/folder/p.name;dest.parent.mkdir(parents=True,exist_ok=True)
                if not dest.exists():shutil.copy2(p,dest)
    for stem in ('manuscript','supplement'):
        p=HERE/f'output/pdf/hstem_tifs_{stem}.pdf'
        if not (before/p.name).exists():shutil.copy2(p,before/p.name)
    refs=OUT/'references';refs.mkdir(exist_ok=True)
    papers=[('early_conv','2106.14881',[2]),('cvt','2103.15808',[3]),
            ('t2t','2101.11986',[3]),('convnext','2201.03545',[3]),
            ('efficientnet','1905.11946',[1]),('shen2023','2207.03001',[6,7,8,9,10,11,12]),
            ('transformer','1706.03762',[3,4]),('ma','2512.12070v1',[3,5,6,11])]
    def one(item):
        name,arxiv,pages=item;p=refs/f'{name}.pdf';url=f'https://arxiv.org/pdf/{arxiv}'
        if not p.exists():
            cached=[HERE/f'output/reconstruction/references/{name}.pdf',HERE/f'tmp/reference/{name}.pdf']
            cached=next((v for v in cached if v.exists()),None)
            if cached:shutil.copy2(cached,p)
            else:
                response=requests.get(url,timeout=45);response.raise_for_status()
                assert response.content.startswith(b'%PDF');p.write_bytes(response.content)
        doc=fitz.open(p)
        for page in pages:
            if page<=len(doc):doc[page-1].get_pixmap(dpi=100).save(refs/f'{name}-{page:02}.png')
        return dict(name=name,url=url,pages=pages,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    with ThreadPoolExecutor(max_workers=4) as pool:records=list(pool.map(one,papers))
    for i,group in enumerate([['early_conv-02','cvt-03','t2t-03'],['convnext-03','efficientnet-01','shen2023-07'],['shen2023-09','shen2023-10','shen2023-11']]):
        sheet=Image.new('RGB',(3*760,1060),'#eee');draw=ImageDraw.Draw(sheet)
        for j,name in enumerate(group):
            im=Image.open(refs/f'{name}.png').convert('RGB');im.thumbnail((745,1010))
            draw.text((j*760+10,6),name,fill='black');sheet.paste(im,(j*760+(760-im.width)//2,30))
        sheet.save(refs/f'sheet-{i+1}.jpg',quality=93)
    (refs/'manifest.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    print('Archived working baseline and rendered eight primary-reference papers.')

if __name__=='__main__':main()
