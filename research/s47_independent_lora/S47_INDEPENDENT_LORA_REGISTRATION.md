# S47 independent-acquisition LoRa replication — DRAFT, NOT FROZEN

Date: 2026-12-01. Formal fits: **0**. Author confirmation: pending. Physical-protocol gate: pending. Finding the raw records resolves availability only; it does not authorize training or establish preprocessing validity.

## Question and data status

Can the current HStem-MHA versus Long-Patch structural advantage repeat on OSU's independent acquisition system? The 50 historical raw records are locally restored and exactly hash-match S07. They have been used in S07 and in a separate `D:/paper2` study; this is independent **acquisition**, not fresh blind confirmation. Additional dates/configurations/locations also have historical results. Any genuinely unused sessions or new physical RXs must receive a separate exposure/identity audit before being described as confirmation data.

Do not transfer a Shen 10-class head to OSU's 25 different transmitters. Train 25-class models from scratch inside OSU; map metadata TX1–25 to indices 0–24.

## Four intended models and compatibility evidence

1. HStem-MHA, current shared front end and two ordinary MHA blocks.
2. Original Long-Patch-MHA, support 350 and the same token interface/backend.
3. Patch-Lite-MHA, parameter control with support 266.
4. Shen-CE, S24 full CIS residual encoder/flattened head with a 25-class classifier. This is not the older rank-16 CIS control.

All four passed CPU synthetic forward/backward checks at input 2 × 2 × 8192 and output 2 × 25; CIS is 2 × 1 × 52 × 126. Exact parameter counts are in `S47_COMPATIBILITY_GATE.json`. This checks interface compatibility, not physical validity or accuracy. `compatibility_gate.py` contains no data loader or training entrypoint.

The current Ma implementation needs same-TX pairs from different source RXs and asserts a 5 × 10 × 160 pool. A single-source-RX experiment cannot provide that supervision. Shen-DANN's source RX task has one class and does not test its original cross-RX objective. Do not import the target RX into training to accommodate either baseline or call an augmentation-only adaptation the original method.

This four-model budget does not include Compute-Matched LP. Therefore S47 cannot establish cross-dataset replication **under matched compute**. If that becomes the primary scientific question, the author can register replacement of auxiliary Patch-Lite with the new candidate **before** target access while retaining 24 fits. Do not add a fifth model silently.

## Physical protocol gate before registration can be frozen

Source-only and synthetic validation must specify: decoding, chirp/SFD boundary, BW/SF inference evidence for every relevant TX, CFO modulo resolution and timing coupling, objective finite/quality/exclusion rules, packet-level versus capture-level gains, and the TrueIB passband. A valid correction may use a predeclared per-packet physical estimate; it may not fit target-wide statistics or target labels. Compensation could erase useful TX hardware frequency characteristics, so its scientific meaning must be stated before using it.

The current 75 RX1 source windows support the existing nominal chirp hypothesis only for accepted examples. The lag-CFO estimator is ambiguous modulo 976.5625 Hz. No correction was validated, fitted or applied. RX2 IQ and extra-setup IQ were not decoded this round. Detection recall lacks a ground-truth transmitted-packet denominator. Both RXs observing the same transmission requires event correspondence evidence; otherwise retain temporal guard bands and make no synchronized-event claim.

## Proposed data and optimization rules, to confirm before training

Directions: RX1→RX2 and RX2→RX1. Proposed seed labels: 5101, 5102, 5103, retained for a fixed budget rather than selected for outcome. Historical compatible time blocks are source train [0,10] s, validation [10.5,14] s and other-RX test [15,20] s; each complete crop and its guard must fit its assigned block. Keep one crop per physical packet, no random overlapping-window split, and no event appearing on both sides of a split. These blocks are within-record temporal splits, not independent sessions. If physical/event checks invalidate them, amend and commit the registration **before any model fit**.

Freeze a joint eligible packet manifest for all methods. Do not drop examples based on one method's failures. Predeclared numeric failures count as failures and are reported. Any physically invalid TX/record needs an explicit source-independent rule and documented class/coverage consequence; do not remove difficult classes because their accuracy is low.

Proposed small-data policy: retain all eligible training packets, no oversampling. For each class y with n_y source packets and total N, weight each packet CE by N/(25 n_y), using a fixed mean weighted loss; source validation averages CE equally over 25 TXs. The weighting and class counts come only from source training labels. Apply the same class policy, common source packet list and source-only checkpoint criterion to all four models. Report the effective unique training packets alongside repeated optimizer exposures.

Proposed shared budget: AdamW lr 0.001, weight decay 0.0005 on all parameters, batch 64, 200 fixed epochs, five-epoch warmup then cosine; source-only AWGN 0–50 dB before model preprocessing; no target-based early stopping. HStem/LP/Patch-Lite share order/noise streams and front/back initialization. Shen-CE retains its original CIS/residual encoder and Xavier initialization; document that equal optimization does not reproduce every original author protocol. Declare the exact physical preprocessing and Native/Strict-IB interpretation before freezing, because Shen-CIS and HStem have different built-in spectral processing.

With historical N=874, a no-drop-last epoch has 14 updates: 2800/fit, **67,200 for 24 fits**. Recompute once from the frozen eligible manifest if physical exclusions change N; do not treat this estimate as an executed budget. Require full model/optimizer/order/noise RNG resume engineering verification before the formal run.

## Evaluation and stopping rules

Primary endpoint: TX-equal accuracy, averaging each of 25 TX accuracies, then seeds and the two RX directions equally. Primary paired contrast: HStem minus Long-Patch. Also report packet-equal accuracy, 25-class macro-F1 with a stated zero-denominator rule, per-TX recall/confusion, per-direction results and three paired seeds, minimum RX-direction performance, eligibility/exclusion counts and training diversity.

Two physical RXs do not support population-RX bootstrap significance. Do not turn packets, overlapping crops, or training seeds into additional independent domains. Show the six paired differences and directional consistency; any within-capture uncertainty is explicitly conditional on these captures. Do not choose a universal acceptance percentage without reference to sample size, class support and uncertainty. Full unfavorable results remain part of the record.

Hard cap: four models × two directions × three seeds = **24** fits after gates and author-confirmed protocol. First seal every selected checkpoint and source log, then evaluate the common target manifest. No retuning detector/CFO/class weights using target accuracy; no added seeds, hidden restarts, or favorable-direction-only reporting.

S46 is historical Shen development. S47 can support cross-acquisition replication if successful, but does not prove receiver causality, arbitrary SF/BW generalization, or adversarial authentication security. WiSig remains a controlled cross-waveform stress test. A concrete closed-set use case is receiver-side classification of already enrolled transmitters under a changed gateway; unknown-device rejection, spoofing/relay attacks and end-to-end gateway energy remain outside current evidence.
