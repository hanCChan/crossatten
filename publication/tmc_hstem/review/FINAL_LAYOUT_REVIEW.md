# Final IEEE layout and figure review

Reviewed 2026-12-11, Asia/Shanghai. **Main: 11 pages; supplement: 8 pages.**
The unmodified IEEEtran v1.8b Computer Society journal class sets page geometry
and typography. No reduced margins, smaller body-size override, or negative
spacing is used. The approximately 12-page target is internal; exact current
TMC stage/anonymity requirements remain as described in the format-source review.

## Visual review rounds

The first round inspected all seven standalone color PNGs, with the frozen data
and source dimensions beside the drawings. The second independent pass inspected
each figure at its actual single-/double-column width inside the complete main
PDF. A further grayscale pass inspected all seven previews. These are actual
agent visual inspections, not a claim of external reviewer or provider approval.

| Figure | Width / final main page | First-pass finding and correction | Final embedded/grayscale finding |
|---|---|---|---|
| 1 System | 3.5 in / 2 | Pairwise links could imply different TX sets at each RX; replaced by a common wireless observation rail. | Source/held-out roles, TX identity, and parameter transfer readable. Dashed transfer and separation survive grayscale. |
| 2 Architecture | 7.16 in / 4 | Checked actual Wi-Fi lengths and distinct final affine stage; corrected math-label syntax. | Tensor progression, overlap inset, both waveform rows, and two independent MHA blocks readable. Grid proportions are explicitly schematic. |
| 3 Allocation | 7.16 in / 5 | Separated full-resolution mixing from final projection; added active-support gap and scalar-coordinate labels. | Equal tokenizer arithmetic, unequal intermediate output size, and FR's support distinction are clear; architectural counts are not called peak memory. |
| 4 Performance | 3.5 in / 6 | Used eight strongest eligible references with zero-based bar axes and retained seed SD. | TIFS22 uncertainty, OSU loss, hatch contrast, and all eight task labels readable. |
| 5 Efficiency | 7.16 in / 8 | Corrected actual OSU method-name lookup and separated the batch-128 latency annotations. | HStem diamond, internal controls, faster/more accurate contrastive model, B1/B128 costs, and memory hatches distinguish alternatives in grayscale. |
| 6 Ablation | 7.16 in / 9 | Crowded worst-RX labels replaced by parenthesized second-line depth ticks; retained all component points. | Selected four-stage marker, factorial cells, mean/SD versus worst-RX markers readable. Caption defines parenthesized values. |
| 7 Physics | 7.16 in / 10 | Corrected histogram density by bin width, moved legends off peaks, and corrected Indoor/Outdoor label offsets. | Raw/augmented line styles, location trade-off, and device recall markers readable; full variation provided in supplement. |

All PDFs are genuinely vector: **zero image XObjects** in every figure and in
both final documents, with text/path SVG sources. Fonts are embedded; no Type 3
fonts. Main labels are approximately 8–10 pt with some compact annotations slightly
smaller. Subscripts, superscripts, and logarithmic tick exponents are naturally
smaller; exact extracted span minima/maxima are recorded in ARTIFACT_QA.json
rather than falsely treating every glyph as an 8-pt label.

## Complete rendered-page pass

Final pages were rendered with Poppler at 130 dpi to `review/rendered/` using
stable three-digit page names. Earlier previews used inconsistent one-/two-digit
padding after the supplement page count changed; these obsolete files were
excluded and the final review used only the stable render directory.

| Document pages | Inspected content and outcome |
|---|---|
| Main 1–3 | Title, 176-word abstract, opening argument, contributions, related work, system definition, stage table, and equations. Two-column body and single-column system figure fit. |
| Main 4–6 | Architecture/allocation figures, Jacobian and training equations, dataset table, metric definitions, and performance bars. No cropped arrows, labels, formulas, or captions. |
| Main 7–9 | Eight-task table, performance interpretation, efficiency figure, ablations, and Discussion. All negative comparisons and uncertainty visible. |
| Main 10–11 | Physics figure, Conclusion, actual AI Acknowledgment, and 24 references with DOI/URL locators. Terminal reference whitespace is left available rather than filled with invented author biographies. |
| Supplement 1–3 | Signal/model details, exact seeds, Macro-F1 conventions, and method coverage. Correct seed identifiers and class-convention table. |
| Supplement 4–6 | Six complete method tables, exclusions/pending labels, missing-weight daggers, and core measured costs. All 71 rows retained. |
| Supplement 7–8 | OSU costs, readable ablation labels, CFO/site/recall variation, historical controls, disclosure/software section, and 11 references. |

The initial supplement had large gaps caused by forced float flushing and stretched
vertical space. Removed the forced section flushes and used ragged-bottom behavior
for the table-heavy supplement, yielding eight readable pages. IEEE's provided
reference trigger balances the final reference columns without changing margins
or font sizes. A balancing-package experiment produced overfull vertical-box
warnings; it was removed. Final logs have **no overfull boxes, unresolved citations,
undefined references, or multiply defined labels**.

`ARTIFACT_QA.json`, `SEED_RECOMPUTATION.json`, `REFERENCE_METADATA.json`, and
`VALE_RESULT.json` record the supporting checks. These checks complement the
visual/scientific/editorial review; they do not certify journal acceptance.
