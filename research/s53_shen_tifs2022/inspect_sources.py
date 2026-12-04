"""Inspect official release pages and document the existing Ma reference PDF."""
from pathlib import Path
from html.parser import HTMLParser
import re
import pymupdf
from urllib.parse import urlsplit,urlunsplit

ROOT=Path(__file__).resolve().parents[2]
EXEC=Path("D:/crossatten/.execution-s53")
REF=EXEC/"references"
REF.mkdir(parents=True,exist_ok=True)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links=[]
        self.text=[]
    def handle_starttag(self,tag,attrs):
        values=dict(attrs)
        for key in ("href","src","data-url","action"):
            if key in values:
                self.links.append(values[key])
    def handle_data(self,data):
        if data.strip():
            self.text.append(data.strip())


def inspect():
    page=Path("D:/crossatten/outputs/s53_dataport_page.html")
    parser=Links()
    parser.feed(page.read_text(encoding="utf-8"))
    print("OFFICIAL LINKS")
    for url in parser.links:
        if any(s in url.lower() for s in ("download","login","zip","file","s3","doi","dataset")):
            parts=urlsplit(url)
            print(urlunsplit((parts.scheme,parts.netloc,parts.path,"","")))
    text=" ".join(parser.text)
    print("PAGE TEXT",text[-8000:])
    (REF/"dataport_page.html").write_bytes(page.read_bytes())
    pdf=Path("D:/crossatten/.execution-s50/ma_tifs_2512.12070v1.pdf")
    with pymupdf.open(pdf) as d:
        for i,p in enumerate(d):
            t=p.get_text()
            if "Fig. 9." in t or "Fig. 9:" in t:
                print("FIGURE 9 PDF PAGE",i+1)
                p.get_pixmap(matrix=pymupdf.Matrix(1.5,1.5)).save(REF/f"ma_page_{i+1}.png")
                (REF/f"ma_page_{i+1}.txt").write_text(t,encoding="utf-8")


if __name__=="__main__":
    inspect()
