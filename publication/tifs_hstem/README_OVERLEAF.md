# Overleaf and evidence reproduction

Upload the ZIP as a new project. Choose pdfLaTeX and select main.tex. With the same compiler, supplement.tex and cover_letter.tex compile independently. The project includes the PDF graphics used by each document and the IEEEtran class and bibliography style. Matching SVGs are supplied for the four updated figure groups. After the authors confirm the metadata, copy author_metadata.example.tex to author_metadata.tex, fill in the details, and recompile.

COMPUTE_EVIDENCE_MANIFEST.json records the pinned new measurements and figure/table derivations. EVIDENCE_SOURCES.json retains historical source hashes. CLAIM_SOURCE_MAP.md and CLAIM_NUMBER_INDEX.csv map statements to the archive.

From the research repository, use Python, NumPy and Matplotlib.

    python publication/tifs_hstem/generate_compute_evidence.py

The exporter reads the frozen Git object and validates the new aggregates, model identities, and device-level count changes. It consumes no raw IQ and starts no training. Historical figures and comparisons are reproducible from the pinned archive and their original scripts. Those scripts apply to the archived paper layout. To compile manually, run latexmk -pdf main.tex in the manuscript directory, then do the same for supplement.tex or cover_letter.tex.

The matched GPU evaluation, historical Native evaluation, and separate WiSig stress test have different protocol scopes. The supplement states the seeds, selection criteria, hardware, precision and evaluation details. Checkpoints, original waveforms, and private editorial correspondence are handled separately.

The revised figures use vector export and color plus marker differentiation. Design reference [Kassis et al., Scientific Visualization Style Guide](https://arxiv.org/abs/2609.00065).
