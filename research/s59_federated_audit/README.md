# S59-A Federated LoRa data audit

This directory audits the user-supplied `D:/crossatten/tifs_2024_dataset.zip`.
It does not train, load classifiers, compute target predictions, or modify the manuscript.

Requested deliverables:

- `DATA_AUDIT.md`: identity, provenance, actual coverage, and conclusions.
- `TX_RX_COVERAGE.csv`: physical inventory from paper Table I, with verified local counts.
- `IQ_FORMAT_AUDIT.md`: observed HDF5 format and physical-statistic limits.
- `SPLIT_PROTOCOL.md`: explicitly unapproved proposed row roles and comparison design.
- `DATA_INTEGRITY_REPORT.md`: archive/member/packet checks, historical comparison scope, and event limits.

The coverage PDF/SVG/PNG is an internal audit visualization. It does not replace a manuscript figure.
`evidence/PROPOSED_ROW_ROLES.csv` is a proposal, not an author-authorized training registration.
No official publisher checksum or hardware serial-number/event log is supplied in the archive.

Reproduce from the worktree root with the project's existing Python environment:

```powershell
& D:/crossatten/.venv/Scripts/python.exe -X utf8 research/s59_federated_audit/extract_archive.py --archive D:/crossatten/tifs_2024_dataset.zip --destination D:/crossatten/data/federated_tifs2024 --output research/s59_federated_audit/evidence/ARCHIVE_MANIFEST.json
& D:/crossatten/.venv/Scripts/python.exe -X utf8 research/s59_federated_audit/audit_iq.py --root D:/crossatten/data/federated_tifs2024/tifs_2024_dataset --output research/s59_federated_audit/evidence --research-root research
& D:/crossatten/.venv/Scripts/python.exe -X utf8 research/s59_federated_audit/build_reports.py
& D:/crossatten/.venv/Scripts/python.exe -X utf8 research/s59_federated_audit/verify_audit.py
```

Extraction refuses to overwrite existing files. Use a fresh explicit destination for a new extraction,
or retain the already completed extraction manifest and begin with the IQ audit.
Report generation uses the LF-normalized official reference snapshots saved under
`D:/crossatten/.execution-s59/official`; URLs and snapshot hashes are in `evidence/SOURCES.json`.
Only `utils.py` and the original license/citation README are included under `sources/`.
The official snapshot is reference material under CC BY-NC-SA 4.0, not project training code.
The original paper and raw IQ are excluded from the deliverable ZIP.

The 44,000 prior-packet comparison covers frozen S53 ledgers and the ten expressly allowed TMC
source/dev caches, with frozen file hashes verified before cache reads. Confirm and protected TMC
IQ are excluded. Exact float32 hashes cannot prove absence of transformed copies or shared
physical transmission events.
