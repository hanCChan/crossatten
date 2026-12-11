# Scientific review

Reviewed 2026-12-11, Asia/Shanghai. This is a separate scientific checking pass by
the writing agent, not an external peer-review endorsement.

The scientific source is the frozen fact package at `e7599333`. Nineteen copied
exports have source paths, fixed source commit, and SHA-256 in
`data/INPUT_MANIFEST.json`. No new training, model forward pass, or target-I/Q read
was performed. `ARTIFACT_QA.json` records the executed integrity/layout checks.

## Numerical and statistical checks

- The complete tables contain all **71** final result rows. Eight main tasks are
  five independent corpora / six entries; ManyRx and ManySig share WiSig.
- HStem beats the strongest eligible external reference on **7/8**, and FR on
  **5/8**. OSU, ManyRx CR, and ManySig CRD remain negative structural comparisons.
- TMC accuracy 98.628333%, worst RX 96.050%, 133,690 parameters; FR accuracy
  97.888333%, worst RX 92.016667%. Federated structural gain is 10.200 pp.
- Recomputed all 16 HStem/FR task/seed summaries from archived scalar/domain
  exports and paired OSU records. Means and sample SDs match frozen summaries
  within 0.00002 pp. TIFS22 uses **5101/5102/5103**, not 201/202/203; prose corrected.
- TIFS22 SD **8.555 pp** is retained, including the plotted uncertainty.
- ManyRx CRD present-label/fixed-10 Macro-F1: FR **87.026836/86.923828**;
  HStem **87.160101/87.160101**. Accuracy is unaffected. No confidence intervals
  or significance claims were fabricated from seed SDs.
- A2 gains 1.450 pp for HStem and 2.597 pp for FR. The structural gap shrinks;
  the text does not call this superadditive synergy. A and A2 differ in views.

## Method and equation checks

- Cross-checked actual stage lengths/channels against checkpoint-audited metadata:
  LoRa 8192→2048→512→128→32; Wi-Fi 256→128→64→32→32. Three BN/GELU stages;
  affine final convolution. Backend: two independent Plain MHA blocks, four
  16-dimensional heads, no FFN or new cross-attention module.
- Corrected Wi-Fi feature description to FFT real/imaginary/log magnitude plus
  masked adjacent-bin phase products; all five channels are frequency-indexed.
  The LoRa occupied-band mask does not apply to Wi-Fi.
- LoRa HStem/FR tokenizer convolution MACs are exactly **42,467,328**. FR's
  full-resolution nonlinear processing is explicit. Long-Patch is the affine
  tokenizer control after the shared nonlinear CNN.
- Re-derived Wi-Fi arithmetic matching from the fixed integer rule: width 32,
  groups 1, kernel 22, stride 8; tokenizer MACs **2,228,224**. Its different total
  parameter counts are disclosed. No all-waveform parameter-matching claim.
- Nominal support 350, jump 256, center 127.5, overlap 94 are convolution-path
  geometry with frozen BN. FR's active probe support is 340. Global FFT/RMS and
  attention prevent interpreting that number as full raw-I/Q decision support.
- The Jacobian is conditioned on shared features; it explains input-dependent
  local processing and does not mathematically prove receiver invariance.

## Cost, intervention, and archival checks

- Core 95.028 M full-model MACs include attention products; OSU 94.766 M uses
  Conv/Linear accounting. Cohorts and conventions remain separate.
- TMC B128 16.7262/35.02365 ms and 388.6045/868.5547 MiB imply a 2.09-fold latency
  ratio and 55.3% memory reduction. Batch 1 is similar. No embedded/energy claim.
- Architectural output-coordinate counts are labeled separately from measured
  memory. CFO densities divide mass by each histogram's actual bin width.
- The six-fit no-CFO intervention preserves both office recovery and outdoor
  loss; complete A2 remains the main method. FR TX1 no-CFO recall SD 57.735 pp
  is reported. No new target measurements were taken to draw the figure.
- Planned H3/NoGELU was never executed. Historical controls remain under their
  original recipe. Fixed token/backend settings are not presented as sweeps.
- Missing-weight flags were initially misread as nonempty strings, including
  the literal `False`. Corrected to explicit true comparison. Exactly **16**
  result rows now have daggers, representing **96** historical WiSig fits.
- Three pending ASKNet-LoRa entries are labeled Pending, separate from failures.
  Configuration counts remain distinct from independent paper-family counts.
- Protected receiver history and 74 reused confirmation output hashes remain
  disclosed. Existing confirmation is not described as a first-ever blind test.

Reference author/title/venue/year/DOI/page metadata were checked against Crossref,
publisher/proceedings records, and the five downloaded TMC PDFs. The 26-entry
bibliography includes two tool references cited in the supplement. Review records
are traceability aids; final scientific authorship remains with the researchers.
