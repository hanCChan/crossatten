HStem Figures 2 and 3 reconstruction
Date: 2026-11-30

Start with output/pdf/hstem_tifs_manuscript.pdf (12 pages), then open
output/reconstruction/RECONSTRUCTION_REVIEW.zh-CN.html or design_review.pdf.

Selected figures: figures/identification_pipeline.svg and matched_tokenizers.svg.
Four rendered alternatives: output/reconstruction/options/fig{2,3}_{A,B}.{svg,pdf,png}.
Previous figures and manuscript: output/reconstruction/before/.
All eight final figures are included; the other six remain unchanged.

Rebuild the four compositions and install the chosen figures:
  python reconstruct_schematics.py --install

Recompile the main manuscript (from this directory):
  python -c "from build_pdfs import build; build('main','hstem_tifs_manuscript.pdf')"

Requirements: Python with numpy, matplotlib, Pillow, PyMuPDF; Inkscape;
Poppler (pdftoppm, pdfinfo, pdffonts, pdfimages); TeX Live with IEEEtran/latexmk.
This environment used the existing installations. No training packages are used.

SCHEMATIC_EVIDENCE.json is a compact copy of the existing frozen structure and
geometry evidence, with source revision identifiers and SHA-256 values.
The architecture rebuild reads it locally and does not require the research Git
history, model checkpoints, waveform archives or GPU. The full evidence audit
in review_reconstruction.py additionally requires the original Git repository.
Do not run prepare_reconstruction.py to establish a new baseline after editing;
the actual starting revision is already preserved under before/.

SVG text and layers are editable. Mathematical glyphs are STIX vector paths.
Times New Roman is required for matching editable SVG appearance. PDF fonts are
embedded. Print the single-option review pages at 100% for 7.10-inch figure width.
The previous/selected comparison sheets are larger pages that retain that width.

No training, feature extraction, model changes or quantitative re-estimation
were performed. Only Fig. 2, Fig. 3, their captions, and float spacing changed.
