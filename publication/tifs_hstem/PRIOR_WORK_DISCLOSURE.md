# Relationship to the companion LoRa study

The related manuscript supplied to the project is “Diagnosing Receiver-Sensitive Out-of-Band Dependencies in LoRa Radio-Frequency Fingerprint Identification,” by Ziyang Wang, Chengcheng Han, Jianhuan Chen, and Xin Zhang. The author-supplied decision letter confirms rejection by IEEE Internet of Things Journal on 1 December 2026 (IoT-75211-2026), with resubmission of that manuscript and its revisions prohibited at that journal. The supplied copy remains an unpublished manuscript; no acceptance, DOI, or publication venue is asserted. See OOB_STATUS.json.

The studies share the public multi-receiver LoRa corpus, RMS normalization, strictly in-band reconstruction, five views, the kernel-7/kernel-5 local front end, and the 32-by-64 token interface. The receiver ledger records development, historical confirmation, and the companion's six-receiver blind evaluation. The current paper uses historically developed receivers.

| Dimension | OOB study | HStem study |
|---|---|---|
| Question | How do trained classifiers depend on receiver-sensitive digital out-of-band information? | How does a classifier's cross-receiver performance change when the RF tokenizer changes at a fixed interface? |
| Intervention | Freeze classifiers and intervene on digital representation pathways, with strictly in-band reconstruction as a control. | Train paired tokenizer configurations under the same recipe. Compare four-stage HStem with Long-Patch and CM-LP-FR at a shared nominal span, stride, center, and attention backend. CM-LP-FR matches tokenizer convolution MACs. |
| Architecture | Large-kernel patch tokenization, an HSTU-style mixer, and an OOB pathway in the corresponding diagnostic arm. | A four-stage tokenizer within the strictly in-band path and two ordinary MHA blocks shared by the architectural controls. |
| Evidence | Pathway dependence across the companion's development and blind cohorts. | Six same-protocol fit pairs with the compute-matched control, historical external comparisons, and paired timing/CFO diagnostics. |

Architecture effects are estimated from paired configurations within the current protocol. Cross-paper accuracy differences also reflect changes in mixer, information pathways, and training and evaluation cohorts. See the [technical overlap audit](../../23-hstem-mechanism-evidence/PAPER_OVERLAP_REVIEW.zh-CN.md) for page references to the author-supplied manuscript.

## Submission classification and supporting records

The corresponding author must assess substantive technical and textual overlap to determine whether the TIFS manuscript is a new manuscript or a resubmission of the rejected work. Different titles and additional experiments do not decide that classification. If it is a resubmission, the current SPS rules require relevant earlier reviews verbatim and an explanation of how they were addressed; applicable resubmission limits also need checking. The private original letter is retained locally, not published in the code repository. No journal was contacted or submission made in this round.

The current manuscript uses the six sealed CM-LP-FR fits and frozen S48-B perturbation comparisons. CM-LP-FR has a rank-64 initialized grouped projection and matches HStem's tokenizer convolution MACs. S47 remains paused while event identities are unresolved. The historical research-registration drafts retain their original status.
