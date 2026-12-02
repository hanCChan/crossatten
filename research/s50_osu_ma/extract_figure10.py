"""Recover Ma's Figure 10 bar values from the public arXiv v1 vector PDF."""
import argparse
from pathlib import Path

import pymupdf

from audit_packets import sha, write_csv

PDF_SHA256 = "48fa0390ba4f7ec960aaee9ebeec365b99855e4917a9825565f150bfefe664ee"
METHODS = ("Spec + Siamese","CIS","CIS + Siamese","Spec","IQ + Siamese","IQ")
SITES = ("Room","Outdoor","Office")


def extract(pdf, output):
    if sha(pdf)!=PDF_SHA256:
        raise ValueError("Expected the archived public arXiv 2512.12070 v1 PDF")
    with pymupdf.open(pdf) as document:
        drawings = document[9].get_drawings()
    boxes = [r for d in drawings if d["fill"]==(1.,1.,1.) and len(d["items"])==1
             and (r:=d["rect"]).contains(pymupdf.Point(180.,275.)) and 225<r.width<227]
    axis, = boxes
    bars = sorted((d for d in drawings if d["fill"] and len(d["items"])==12 and axis.contains(d["rect"])
                   and abs(d["rect"].y1-axis.y1)<1e-3),key=lambda d:d["rect"].x0)
    rows = []
    for method, path in zip(METHODS,bars,strict=True):
        for site,label in enumerate(SITES,1):
            rectangle = path["items"][4*(site-1):4*site]
            top = min(point.y for op,*points in rectangle if op=="l" for point in points)
            value = 100*(axis.y1-top)/axis.height
            reconstructed = round(value*4)/4
            if abs(reconstructed-value)>.003:
                raise ValueError(f"Vector bar does not match the 400-packet grid: {method}/{label}")
            rows.append({"method":method,"location":site,"figure_label":label,
                         "accuracy_pct_from_vector":f"{reconstructed:.2f}","measured_vector_pct":f"{value:.5f}"})
    write_csv(output,rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf",type=Path)
    parser.add_argument("csv",type=Path)
    args=parser.parse_args()
    extract(args.pdf,args.csv)
