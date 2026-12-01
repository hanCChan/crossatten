# S46 Compute-Matched Long-Patch: implemented design and draft registration

Date: 2026-12-01. Baseline: `6b91fac019a27a5654ace9fddac9eebd9a033d59`.
Status: **synthetic architecture checks passed; formal training not authorized**. One candidate was implemented without architecture or width search. No fit, optimizer update, target waveform access, or scientific model inference was performed.

## Candidate and verified accounting

The shared CNN supplies 8192 positions × 32 channels. Only its tokenizer is replaced:

```
Conv1d(32,76,1,bias=True) → BN76 → GELU
Conv1d(76,32,1,bias=True)
Conv1d(32,56,340,stride=256,padding=42,groups=8,bias=True)
Conv1d(56,64,1,bias=True)
```

| Quantity | HStem | Original Long-Patch | New candidate |
|---|---:|---:|---:|
| Whole-model parameters | 133,690 | 138,346 | 132,070 |
| Tokenizer parameters | 86,608 | 91,264 | 84,988 |
| Tokenizer Conv MAC/packet | 42,467,328 | 2,916,352 | 42,397,696 |
| Tokens × width | 32 × 64 | 32 × 64 | 32 × 64 |
| Nominal support / stride | 350 / 256 | 350 / 256 | 350 / 256 |
| First-token center / adjacent overlap | 127.5 / 94 | 127.5 / 94 | 127.5 / 94 |

Relative to HStem the new candidate is −1.2118% in whole-model parameters and −0.1640% in tokenizer convolution MACs, within the proposed 2% limits. Its four Conv MAC counts are 19,922,944; 19,922,944; 2,437,120; 114,688. A MAC is one multiply–accumulate, not two operations. FFT, BN/GELU, memory traffic and execution overhead are excluded; no latency equivalence has been measured. The older 95.028M/55.477M totals include selected non-convolution operations and must not be mixed with convolution-only totals.

## What this controls and what it leaves open

This tests whether progressive aggregation outperforms **this particular** one-shot spatial projection after granting comparable parameters and tokenizer convolution work plus high-resolution channel mixing. It does not uniquely identify a causal contribution of spatial hierarchy.

An additional limitation found during implementation is structural: the final 56→64 pointwise affine map bounds the dimension of each output token's affine image by 56. Its weight rank is 56 in every checked initialization. HStem has no imposed final 56-dimensional bottleneck. Equal parameter/MAC counts therefore do not equate representational capacity. The candidate also has one BN/GELU pair versus HStem's three, and different grouping/widths. Keep these limitations in any result interpretation; do not silently revise the candidate or add a width search after observing target results.

Patch-Lite is a parameter control with nominal support **266**, not a same-support control. Support calculations refer to the convolutional index grid at frozen BN; the global spectral views/normalizations preclude interpreting 350 as an end-to-end physical time locality proof.

## Engineering evidence

`S46_ARCHITECTURE_GATE.json` contains all six fold/seed checks. Actual input shape is 2 × 2 × 8192 and output shape 2 × 10. Shared front/back parameters and buffers match the archived initialization for folds 0/1 and seed labels 201/202/203. Candidate reconstruction is deterministic; all parameters receive finite gradients; in-memory state-dict restoration reproduces logits exactly. The second token's gradient occupies shared-CNN positions 214…553 in both architectures: 340 positions, expanding to nominal support 350 through the shared CNN.

Historical `pairing.json` and `config.json` use differently scoped fields named `initial_shared_sha256`. Pairing hashes include names and all non-tokenizer tensors, including MHA; the earlier generic config hash excludes mixer blocks. Only like-scoped hashes were compared. This is not an initialization mismatch.

Verified CPU environment: Python 3.11.8, PyTorch 2.5.0+cu124. A complete optimizer/CUDA/RNG resume is **not yet runtime-verified**. Before any formal fit, test the intended training harness on synthetic tensors, including optimizer state and order/noise RNG, and verify source-only data permissions. No training launcher is provided in this first-round implementation.

## Draft six-fit protocol — author confirmation pending

Use existing P-H5×160, folds 0/1, seed labels 201/202/203; derive the data seed with `stable_seed('P-H5x160',fold,seed)`. Reuse archived HStem and Long-Patch results without retraining or replacing them. Initialize the new tokenizer with `stable_seed('S46-ComputeMatchedLP',data_seed)` in a private CPU RNG scope; preserve common initialization and training order/noise streams.

Match the actual S26 recipe: 8000 source training and 2000 source-validation packets; AdamW lr 0.001 and weight decay 0.0005 on **all** model parameters, including biases and BN/LN affine parameters; batch 64; 125 updates/epoch; 200 fixed epochs, five warmup epochs then cosine. AWGN SNR is uniform over 0–50 dB, applied to raw IQ before model RMS/in-band processing, source training only. Minimum clean source RX-equal cross-entropy selects the checkpoint; selection can precede epoch 200 without stopping training. FP32, no AMP, deterministic cuDNN, matmul TF32 off, cuDNN TF32 on, matching archived training. The separate inference timing session has both TF32 settings off.

BN epsilon 1e−5, momentum 0.1; LN epsilon 1e−5; shared LeakyReLU slope 0.01; no attention/dropout branch in PlainMHA. Conv/Linear modules retain PyTorch default initialization; BN/LN scales start at one and biases at zero; learned position entries start at zero. Record library versions and exact common-weight hashes rather than implying all modules use Xavier.

The maximum is **6 new fits, 150,000 optimizer updates**, excluding engineering checks. Before target evaluation seal all six selected checkpoints, source histories, packet IDs, code/config hashes and initial common-state hashes. Evaluate the common frozen target packets once as a batch of analyses; report RX-equal accuracy, macro-F1, worst RX, all six paired deltas, parameter/MAC scope and separately measured costs. Retain unsuccessful and interrupted attempts; resume the same run from its complete checkpoint instead of adding a seed.

Primary contrast: HStem minus new candidate. Proposed decision criteria, still requiring author confirmation before fitting: mean ≥0.5 pp, positive mean in both folds, at least 5/6 positive run pairs, lower conditional paired RX-bootstrap endpoint >0. Use the same archived paired resampling procedure and RX identities. This is a conditional analysis of historically developed RXs, not inference over an independent RX population. The 0.5 pp cutoff is a practical proposed threshold, not a universal significance boundary.

If gains shrink, acknowledge the role of compute allocation; if the candidate wins, revise the efficiency/structure narrative and retain the result. No replacement candidate, additional seeds, or target-score-driven rescue. A favorable result supports this bounded comparison; it does not remove the rank/normalization differences.

Run only the synthetic gate with:
`D:/crossatten/.venv/Scripts/python.exe research/s46_compute_matched/architecture_gate.py`.
