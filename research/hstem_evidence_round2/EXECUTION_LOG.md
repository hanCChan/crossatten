# Second-round execution record

Client date: 2026-12-01. This command/result index is transcribed from tool execution output; the per-case machine logs referenced below are the primary numeric records. All commands ran in the tifs-hstem-submission worktree. No formal model fit or real classifier inference ran.

| Command / check | Outcome | Retained evidence |
|---|---|---|
| S46-B engineering gate, first run | Six seeds passed; 18 synthetic optimizer updates | Later expanded final six-case artifact plus ENGINEERING_ATTEMPTS.json |
| S45-B synthetic gate, first fixture | Failed when a shorter out-of-format frame did not fill the fixed diagnostic context | INITIAL_FIXTURE_FAILURE.txt; explicit zero-padding fixture fix; estimator/thresholds unchanged |
| S45-B synthetic gate, corrected fixture | 630 cases retained; high-SNR gate passed | SYNTHETIC_CASES.csv, S45B_SYNTHETIC_GATE.json |
| S45-B source_audit.py --run-id s45b_source_v1 | 75/75 selected source windows passed consistency; 1,094,400 complex samples | 75-row access JSONL, SOURCE_PHYSICS_QC.csv, S45B_SOURCE_GATE.json |
| S46-B engineering gate, IO/reference-rank extension | Six seeds passed; another 18 synthetic updates | Final detailed artifact and attempts record |
| S46-B process_resume_gate.py | Fresh Python child process reproduced model/BN/AdamW/logits/loss and RNG exactly; 3 synthetic updates | S46B_PROCESS_RESUME_GATE.json and trusted local scratch checkpoint checksum; child stdout was empty |
| S48 synthetic_tests.py | Identity/content/collapse/zero-norm tests passed | S48_SYNTHETIC_GATE.json |
| S45-B fractional_gate.py | 30 additional noiseless fractional-timing cases passed | FRACTIONAL_TIMING_GATE.json |
| S46-B engineering gate, filename/partition permission extension | Six seeds passed; another 18 synthetic updates; forbidden openers never invoked | S46B_ENGINEERING_GATE.json with permission checks |
| S46-B compatibility_25.py | 25-class forward/backward and common HStem/head initialization passed | S47_FR_COMPATIBILITY_GATE.json; no optimizer update |
| S48 synthetic_tests.py, macro-F1 extension | Identity zero drop and class-permutation 100 pp accuracy/macro-F1 drop passed | Final S48_SYNTHETIC_GATE.json |
| plot_audits.py and render inspection | Two vector audit figures exported and visually checked; legend moved clear of bars | PDF/SVG/PNG, PDF render PNG, FIGURE_PROVENANCE.json, captions/alt text |
| validate_and_package.py | 424 old files identical; all provenance/gates/access ranges/draft budgets verified | ROUND2_VALIDATION.json; archive DELIVERY_MANIFEST.json |

Across the recorded recovery-engineering executions there were 57 optimizer updates on synthetic tensors only. These are not 57 scientific fits, and do not consume the proposed 6/24 fit budgets. No target accuracy, target-waveform statistics, extra seeds, or architecture sweep selected this candidate.

The 0 and −10 dB quality-check rejections (210 cases) and all eight out-of-format checks remain in the data. The source checks are conditional on archived accepted detections and provide neither a full detector-recall denominator nor calibrated real CFO truth.
