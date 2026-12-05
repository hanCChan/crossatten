# S59-B cross-hardware validation

Authorized formal matrix: four models, N210 A to RTL and reverse, paired seed labels
201/202/203, 24 from-scratch fits. Each fit uses 1,600 source-training packets,
400 clean source-validation packets, and 200 epochs / 5,000 updates. All methods
use S58's exact A2 two-view CE kernel, AdamW 0.001 / 0.0005, 5-epoch warmup and cosine.
There is no EMA, target BN recalibration, target pseudo-labeling, or architecture search.

Only N210 A and RTL are used. N210 B/C/D do not enter this experiment.
All 24 selected source-only checkpoints must be sealed before target-model evaluation.
The current author instruction authorizes launch after the necessary checks without another approval.

From the worktree root:

```powershell
& D:/crossatten/.venv/Scripts/python.exe -u -X utf8 research/s59_cross_hardware/s59.py check
& D:/crossatten/.venv/Scripts/python.exe -u -X utf8 research/s59_cross_hardware/s59.py register
& D:/crossatten/.venv/Scripts/python.exe -u -X utf8 research/s59_cross_hardware/pipeline.py
```

Run `check` only before registration. It creates source caches, validates architecture,
paired augmentation, finite gradients, exact recovery and target access denial, then
uses two fixed ten-epoch source-only learning diagnostics (500 updates total), whose
weights are discarded. Formal runs start afresh from the recorded paired initialization.
The diagnostics are not a hyperparameter search and do not prove full 200-epoch convergence.

The pipeline resumes exact model/optimizer/RNG checkpoints at completed epochs,
skips only verified complete jobs, trains the entire frozen matrix, seals all fits,
evaluates all targets, benchmarks source-only inference, writes the Chinese report,
commits/pushes result metadata and predictions, and packages all 24 selected checkpoints.

Runtime, source caches, checkpoints and logs:
`D:/crossatten/.execution-s59b/`.
Registration, authorization, source/target ledgers and seal: `evidence/`.
Results, per-TX/per-seed confusion and predictions: `results/`.
Final local package: `D:/crossatten/outputs/S59_CROSS_HARDWARE_RESULTS.zip`.
Model weights are included in the local ZIP, not automatically uploaded as GitHub blobs.

Monitor `runner.stdout.log`, `runner.stderr.log`, `RUNNER_STATUS.json`, individual
`runs/<job>/history.csv`, and `RUNNER_ERROR.json` if present.
Do not edit frozen code or source manifests while the registered matrix is running.
S58 and the manuscript remain unchanged. Exact event independence is not established;
source validation is from the source RX, and paired-seed uncertainty does not represent
a population of receiver hardware.
