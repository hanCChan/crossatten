# HStem: IEEE TMC English submission draft

**Main paper: 11 pages. Supplement: 8 pages. Seven newly drawn native vector figures.**

Title: *Hierarchical RF Tokenization for Efficient Cross-Receiver Fingerprint Identification*.

The project uses the unmodified IEEEtran Computer Society journal class with the
`10pt,journal,compsoc` options. The main paper follows the requested approximately
12-page internal target. Margins, body size, and line spacing have not been reduced.
The exact current TMC submission-stage/anonymity rules remain to be checked in the
journal submission system; the draft does not assert an independently verified
18-page allowance. Author names, affiliations, corresponding author, and biographies
await the authors' information. No author identity was inferred from a username.

## Read or upload

- `output/main.pdf`: full English paper, including references and actual AI disclosure.
- `output/supplement.pdf`: model details, all 71 result rows, 16 HStem/FR seed summaries,
  complete cost tables, ablations, CFO intervention, and artifact availability.
- Upload the Overleaf ZIP, choose `main.tex` as the main document, and use pdfLaTeX.
  Select `supplement.tex` to build the separate supplement. Both share `references.bib`.
- Add an `author_metadata.tex` containing the IEEE `\author{...}` declaration when the
  final author order and affiliations are available. The current blank author block
  is a review convenience, not a claim about the journal's anonymity policy.

## Build locally

```console
python build.py
```

This requires Python and a TeX distribution with pdfLaTeX/BibTeX. It compiles both
documents using the included, unmodified IEEEtran class and bibliography style.
The supplied PDFs allow immediate review without rebuilding.

To redraw all figures from the copied scalar CSVs:

```console
python build.py --redraw
```

Redrawing additionally requires Matplotlib, NumPy, and Arial (or an explicitly
reviewed compatible font replacement). `figure_sources/requirements.txt` records
the figure/review Python dependencies. `figure_sources/*.svg` are editable text/path
sources; `figures/*.pdf` are the files included by LaTeX. PNGs are review previews.

`figure_sources/prepare_data.py` and `prepare_supplement.py` are the extraction
scripts for the complete repository at the pinned fact commit. They need that
repository's frozen exports. The standalone ZIP already contains the extracted
CSV inputs, generated tables, and source/hash manifest. Ordinary TeX compilation
and figure redrawing need no experiment weights, raw I/Q, provider key, or network.

`python package_overleaf.py --test` packages the project and compiles both documents
in a newly extracted directory. The delivered ZIP passed this test, with identical
page counts and extracted text; see `review/OVERLEAF_TEST.json`.

## Scientific source and review

Fact package: [`e7599333`](https://github.com/hanCChan/crossatten/commit/e75993333b57d3e8ef3c01d5f2c8060028352c13).
Writing branch: `writing/tmc-hstem-submission`. Existing manuscripts and experiment
archives are preserved. New training runs: **0**. New model inference runs: **0**.

The four requested review records are in `review/`. The JSON checks supplement
the actual paragraph and rendered-page reviews; they are not journal acceptance
certificates. `review/PAPERBANANA_DESIGN_REVIEW.md` describes the local workflow
and explicitly records that no provider-backed image/critic run occurred.
`review/AI_USAGE_DISCLOSURE.md` identifies the generated content for author
confirmation. The supplement cites PaperBanana and Scientific Agent Skills.

Reviewed builds: Windows, Python 3.11 environment, Matplotlib 3.10.0, NumPy 1.26.4,
TeX Live 2026, IEEEtran v1.8b, and Vale 3.29.0. Exact renderer and package information
is recorded in the generated outputs/review records where applicable.
