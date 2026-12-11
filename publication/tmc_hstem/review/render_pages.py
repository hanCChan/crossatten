"""Render final documents with Poppler; stable numbering avoids stale-page previews."""
import subprocess
from pathlib import Path
from PIL import Image,ImageDraw
PAPER=Path(__file__).resolve().parents[1]
for name in ['main','supplement']:
 dest=PAPER/'review/rendered'/name;dest.mkdir(parents=True,exist_ok=True)
 subprocess.run(['pdftoppm','-r','130','-png',str(PAPER/'output'/(name+'.pdf')),str(dest/'poppler')],check=True)
 sources=sorted(dest.glob('poppler-*.png'),key=lambda p:int(p.stem.split('-')[-1]))
 pages=[]
 for i,p in enumerate(sources,1):
  out=dest/f'page-{i:03d}.png';p.replace(out);pages.append(out)
 thumbw=300;thumbh=410;sheet=Image.new('RGB',(thumbw*3,thumbh*((len(pages)+2)//3)),'#eeeeee');draw=ImageDraw.Draw(sheet)
 for i,p in enumerate(pages):
  img=Image.open(p).convert('RGB');img.thumbnail((thumbw-12,thumbh-22));x=(i%3)*thumbw+6;y=(i//3)*thumbh+18
  sheet.paste(img,(x,y));draw.text((x,y-15),f'{name}: {i+1}',fill='black')
 sheet.save(PAPER/'review'/f'{name}_contact.png');print(name,len(pages),'pages rendered')
