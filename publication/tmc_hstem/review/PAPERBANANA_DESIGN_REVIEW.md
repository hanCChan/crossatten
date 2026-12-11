# Figure design workflow and actual execution

The user-requested Codex PaperBanana skill was installed from
[PlutoLei/paperbanana-skill](https://github.com/PlutoLei/paperbanana-skill/tree/master/plugins/paperbanana/skills/paperbanana).
The official [PaperBanana skill](https://github.com/dwzhu-pku/PaperBanana/blob/main/skill/SKILL.md)
and command documentation were read. A task-owned copy of the official CLI/help
files was inspected and `skill/run.py --help` ran successfully. Full clone attempts
encountered network EOF errors. No large illustration dataset was downloaded.

No configured image-generation API/backend was available. **No image provider,
VLM critic, automatic PaperBanana score, or remote generation run was executed.**
The user explicitly permitted a native-vector fallback. No private experimental
manuscript or results were transmitted to an image provider.

The five design roles were applied locally in sequence:

1. **Retriever:** read five real TMC papers and inspect their full PDF layouts,
   method figures, and result panels; records are in TMC_REFERENCE_STYLE_REVIEW.
2. **Planner:** assign system context, token construction, computation placement,
   eight-task comparison, deployment costs, ablations, and CFO trade-off to seven
   distinct figures. Two are single-column; five are double-column.
3. **Stylist:** white backgrounds, Arial, restrained navy/gray/orange, thin axes,
   no gradient/shadow/cartoon, compact shared legends, marker/hatch redundancy.
4. **Visualizer:** draw all paths, tensors, arrows, text, axes, and data marks in
   Matplotlib from frozen CSVs and actual model dimensions. Export real PDF/SVG.
5. **Critic:** inspect standalone PNGs, revise specific issues, then independently
   inspect the figures embedded at their final IEEE column widths. Grayscale
   previews and font/vector checks supplement visual review.

First-pass changes: replaced misleading pairwise TX/RX links with a common wireless
observation rail; corrected actual OSU method names in the footprint plot; separated
batch-128 latency annotations; replaced crowded depth/worst-RX labels with two-line
ticks; corrected CFO site-label offsets; moved histogram legends clear of peaks;
normalized densities using actual bin widths. The second pass inspected final
double-column pages and captions. Detailed page/figure findings are in
FINAL_LAYOUT_REVIEW. No provider review state is falsely labeled “accepted.”

All seven PDFs contain **zero raster images** and embedded fonts, with editable
text/path SVGs. These are original vector drawings, not generated PNGs placed in
PDF containers. PaperBanana and Scientific Agent Skills are cited in the
supplement's software section, with actual assistance disclosed separately.
