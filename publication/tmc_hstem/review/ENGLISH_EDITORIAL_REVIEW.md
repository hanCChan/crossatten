# English editorial review

Reviewed 2026-12-11 after the separate scientific pass. Both complete English
documents received paragraph-level semantic editing by the writing agent. This
is not represented as a human native-speaker certificate.

The main text now leads with the receiving-infrastructure problem, compact local
feature construction, and the observed accuracy/execution trade-off. Contributions
identify the method, the controlled computation study, and empirical physical
analysis. Related work is organized by receiver robustness, efficient inference,
and feature construction. Results discuss the principal patterns instead of
reciting every table row. Experimental limitations are concentrated in Discussion
and the relevant metric/table notes.

The paragraph pass checked agreement, articles, count/mass nouns, method-present
and experiment-past tense, prepositions, parallel contributions, acronym first use,
antecedents, punctuation, and sentence length. HStem, CM-LP-FR/FR, Long-Patch,
Plain MHA, CR/CRD, seed SD, worst-domain accuracy, and percentage points are used
consistently. CFO-related augmentation is treated as carrying both device and
domain information. Scope qualification follows the positive finding where needed.

Specific edits included:

- Replaced ambiguous “reduces latency by 2.09 times” with a **2.09-fold speedup in
  median latency**, tied to batch 128, the measured GPU, and the matched control.
- Described A2's narrowing of the structural mean gap directly; removed a possible
  interpretation as superadditive synergy.
- Separated waveform-design transfer from transfer of trained model weights.
- Replaced raw Python tuple labels in the supplemental ablation table with
  “H2 + A2,” “A2 without CFO,” and other readable scientific labels.
- Retained the substantial TIFS22 variability and the OSU/WiSig losses in active,
  direct prose, without repetitive defensive paragraphs.

Auxiliary tooling was actually executed: **Vale 3.29.0**, with the local
`HStem/Agreement`, `HStem/RepeatedWord`, and `HStem/Boilerplate` rules in
`review/styles/`. `detex -l` extracted prose from both TeX files; the command and
output are reproduced by `python review/run_editorial_check.py`.
The final Vale output is `{}` and exit status 0. These intentionally limited rules
detect common agreement errors, repeated words, and stock phrasing; they are not
a comprehensive grammar or spelling engine. The paragraph-level review, not the
zero-alert count, supports the language revision. No known language issue remains
from this pass; authors should still make disciplinary/voice preferences explicit
when editing the draft.
