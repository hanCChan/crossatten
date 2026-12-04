"""Recover all sixty Ma Figure 9 reference bars from the archived vector PDF."""
from pathlib import Path
from hashlib import file_digest
import csv
import json
import shutil
import pymupdf

HERE=Path(__file__).resolve().parent
OUT=HERE/"references"
PDF=Path("D:/crossatten/.execution-s50/ma_tifs_2512.12070v1.pdf")
EXPECTED="48fa0390ba4f7ec960aaee9ebeec365b99855e4917a9825565f150bfefe664ee"
METHODS=("Spec + Siamese","CIS","CIS + Siamese","Spec","IQ + Siamese","IQ")


def main():
    with PDF.open("rb") as f:
        if file_digest(f,"sha256").hexdigest()!=EXPECTED:
            raise ValueError("Reference PDF differs")
    OUT.mkdir(parents=True,exist_ok=True)
    with pymupdf.open(PDF) as doc:
        page=doc[9]
        drawings=page.get_drawings()
        axes=sorted([d["rect"] for d in drawings if d["fill"]==(1.,1.,1.) and len(d["items"])==1
                     and d["rect"].y1<170 and 90<d["rect"].height<110 and 80<d["rect"].width<280],key=lambda r:r.x0)
        if len(axes)!=3:
            raise ValueError("Expected three Figure 9 panels")
        rows=[]
        first=1
        for panel,(axis,count) in enumerate(zip(axes,(6,2,2),strict=True),1):
            bars=sorted([d for d in drawings if d["fill"] is not None and len(d["items"])==4*count
                         and axis.contains(d["rect"]) and abs(d["rect"].y1-axis.y1)<.001],key=lambda d:d["rect"].x0)
            if len(bars)!=6:
                raise ValueError("Expected six methods per panel")
            for method,path in zip(METHODS,bars,strict=True):
                for k in range(count):
                    points=[p for op,*ps in path["items"][k*4:(k+1)*4] if op=="l" for p in ps]
                    top=min(p.y for p in points)
                    raw=100*(axis.y1-top)/axis.height
                    nearest=round(raw,3)
                    if not 0<=raw<=100:
                        raise ValueError(f"Bar outside accuracy axis: {method}/D{first+k}/{raw}")
                    rows.append(dict(method=method,scenario=f"D{first+k}",panel=panel,
                                     accuracy_pct=nearest,display_one_decimal_pct=round(nearest,1),vector_estimate_pct=raw,
                                     source="Ma arXiv 2512.12070v1 Figure 9; published reference"))
            first+=count
        row=next(r for r in rows if r["method"]==METHODS[0] and r["scenario"]=="D10")
        if row["display_one_decimal_pct"]!=91.2:
            raise ValueError(f"D10 differs from the published text: {row}")
        clip=pymupdf.Rect(42,44,575,225)
        page.get_pixmap(matrix=pymupdf.Matrix(3,3),clip=clip).save(OUT/"MA_FIGURE9.png")
        cropped=pymupdf.open()
        cropped.insert_pdf(doc,from_page=9,to_page=9)
        cropped[0].set_cropbox(clip)
        cropped.save(OUT/"MA_FIGURE9.pdf")
        cropped.close()
    with (OUT/"S53_MA_FIGURE9.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (OUT/"S53_MA_REFERENCE.json").write_text(json.dumps(dict(
        source_url="https://arxiv.org/pdf/2512.12070v1",pdf_sha256=EXPECTED,page=10,figure=9,
        number_of_bars=len(rows),reported_rounding_percentage_points=.001,
        packet_grid_assumption=None,
        all_values_are_published_reference_not_local_results=True),indent=2)+"\n",encoding="utf-8")
    print("Extracted 60 Figure 9 reference bars; D10 Spec+Siamese",row["accuracy_pct"],
          "%, published text rounds to 91.2%",flush=True)


if __name__=="__main__":
    main()
