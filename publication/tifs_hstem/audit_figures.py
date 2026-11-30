"""Check schematic and result PDFs and render comparative review assets."""

import json
import re
import subprocess
from xml.etree import ElementTree

import pymupdf

from build_review import FIGURES, render
from build_tables import HERE, git_bytes


BASELINE = "f799ba4d2f004ffaec5c4feb9c5f8f090f7ec0b7"
OUT = HERE / "output/figure_review"
SVG_TEXT = "{http://www.w3.org/2000/svg}text"
FOOT = "Times labels, PDF vectors, and data markers are independently inspectable."


def poppler(tool, file, *args):
    return subprocess.check_output([tool, *args, str(file)], text=True, encoding="utf-8",
                                   errors="replace")


def check_figure(file):
    font_lines = poppler("pdffonts", file).splitlines()[2:]
    for row in font_lines:
        flags = re.search(r"\s+(yes|no)\s+(yes|no)\s+(yes|no)\s+\d+\s+\d+\s*$", row)
        if not flags or flags[1] != "yes" or "Type 3" in row:
            raise ValueError(f"Unexpected PDF font in {file.name}: {row}")
    if not font_lines:
        raise ValueError(f"No text fonts in {file.name}")
    image_lines = [line for line in poppler("pdfimages", file, "-list").splitlines()[2:]
                   if line.strip()]
    if image_lines:
        raise ValueError(f"Raster image in {file.name}: {image_lines}")
    info = poppler("pdfinfo", file)
    size = re.search(r"Page size:\s+([0-9.]+) x ([0-9.]+) pts", info)
    if not size or abs(float(size[1])-511.2) > .6:
        raise ValueError(f"Unexpected PDF page width: {file.name}")
    svg = ElementTree.parse(file.with_suffix(".svg"))
    editable = len(svg.findall(f".//{SVG_TEXT}"))
    if not editable:
        raise ValueError(f"No editable SVG text: {file.name}")
    return {"figure": file.name, "pdf_width_pt": float(size[1]), "pdf_height_pt": float(size[2]),
            "fonts": [row.split()[0] for row in font_lines], "embedded_fonts": True,
            "type3_fonts": 0, "images": 0, "editable_svg_text_elements": editable}


def pair_sheet(doc, first, second, title, labels):
    page = doc.new_page(width=1080, height=389)
    page.insert_text((15, 22), title, fontname="hebo", fontsize=12)
    for ix, (figure, label) in enumerate(zip((first, second), labels)):
        x = 15 + ix*535
        page.insert_text((x, 49), label, fontsize=10)
        page.show_pdf_page(pymupdf.Rect(x, 61, x+515, 356), figure, 0)
    page.insert_text((15, 377), FOOT, fontsize=8, color=(.31, .34, .35))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    color = OUT / "600dpi"
    color.mkdir(exist_ok=True)
    gray = HERE / "tmp/review/figure_gray"
    gray.mkdir(parents=True, exist_ok=True)
    alternate = OUT / "alternatives"
    records = []
    with pymupdf.open() as comparison, pymupdf.open() as options:
        for number, (title, stem) in enumerate(FIGURES, 1):
            file = HERE / "figures" / f"{stem}.pdf"
            records.append(dict(variant="selected", **check_figure(file)))
            old_bytes = git_bytes("show", f"{BASELINE}:publication/tifs_hstem/figures/{stem}.pdf")
            with pymupdf.open(stream=old_bytes, filetype="pdf") as old, pymupdf.open(file) as new:
                pair_sheet(comparison, old, new, f"Fig. {number}  |  {title}",
                           (f"Previous revision ({BASELINE[:7]})", "Revised manuscript"))
                render(new[0], 600).save(color / f"fig-{number:02}.png", optimize=True, dpi=(600, 600))
                render(new[0], 200, grayscale=True).save(gray / f"fig-{number:02}.png")
                draft_file = alternate / file.name
                if number <= 3 and draft_file.exists():
                    records.append(dict(variant="alternative", **check_figure(draft_file)))
                    with pymupdf.open(draft_file) as draft:
                        pair_sheet(options, new, draft, f"Fig. {number}  |  Composition study",
                                   ("A / selected", "B / alternative"))
                        render(draft[0], 600).save(draft_file.with_suffix(".png"), optimize=True, dpi=(600, 600))
        comparison.set_metadata({"title": "HStem main figures - previous and revised"})
        comparison.save(OUT / "figure_comparison.pdf", deflate=True)
        if len(options):
            options.set_metadata({"title": "HStem schematic composition options"})
            options.save(OUT / "schematic_options.pdf", deflate=True)
    (OUT / "vector_audit.json").write_text(json.dumps(records, indent=2)+"\n",
                                          encoding="utf-8", newline="\n")
    print(f"Checked {len(records)} SVG/PDF pairs and rendered eight 600-dpi main figures.")


if __name__ == "__main__":
    main()
