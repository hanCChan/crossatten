---
name: tifs-rf-figure-design
description: Design, edit and verify the publication figures in the HStem RF fingerprinting manuscript, including editable system and tokenizer schematics and plots built from frozen results. Use for publication/tifs_hstem artwork, figure evidence, or print-size visual review.
---

Read [the manuscript figure style](../../../publication/tifs_hstem/FIGURE_STYLE.md) before changing an existing figure. Read [the reference review](../../../publication/tifs_hstem/FIGURE_REFERENCE_REVIEW.zh-CN.md) when designing an alternate composition or changing the type of graphic.

- Use `draw_schematics.py` and `export_vector.py` for the radio scene, architecture and dependency graph. Keep connectors, operators, text and scientific objects editable. Verify dimensions against the registered method geometry. For support, show the captured feature coordinates and the stated padding convention.
- Use `build_figures.py` and `paper_style.py` for frozen results. Read numeric inputs through `EVIDENCE_SOURCES.json` and `figure_data/`. Keep confidence conditions and fit identities. `export_pca_centroids.py` verifies the archived embedding digest before deriving the aggregate PCA. Rebuilding the plots uses the already exported JSON.
- Use `build_pdfs.py`, `build_review.py` and `audit_figures.py` for review. Check IEEEtran pages, fonts, vectors, 600-dpi renders and grayscale. Open the figure PDFs at their final width and at 200%, and verify that each caption describes all visual marks.
- Keep the artwork pipeline local for unpublished evidence. External schematic generators are only for separately authorized, non-sensitive concept drafts.
