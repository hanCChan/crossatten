# S65+ 外部强基线最终结果（详细）

生成时间：2026-12-09T08:35:19+08:00。结论：**INCOMPLETE_EXTERNAL_QUALIFICATION**。

本地登记的 33/33 个 LoRa 补充 fit 已完成且无队列异常，完整目标预测和逐 RX 指标已封存。五项均按论文家族而非显示名称计数；同一论文的变体不拆分。只有 G1–G5 全部通过，外部家族才进入覆盖数。性能指标不用于筛除方法或挑选随机种子。

## 覆盖与结论

| 条目 | 合格独立论文家族 | 要求 | 缺口 | 合格家族 |
|---|---:|---:|---:|---|
| TMC | 4 | 5 | 1 | FAN/IB-RFF, Ma, Shen-TIFS22-Triplet-CIS, Shen-CE/Shen-DANN |
| TIFS22 | 5 | 5 | 0 | Federated-Centralized-Contrastive, FAN/IB-RFF, Ma-Siamese-NativeValidation/Ma-Spec-Siamese, Shen-TIFS22-Triplet-CIS, WaveMLP-LoRa-Unified |
| Federated | 4 | 5 | 1 | FAN/IB-RFF, Ma-SingleRX, Shen-TIFS22-Triplet-CIS, Shen-CE-common-band |
| ManyRx | 5 | 5 | 0 | ASKNet, Cai-Domain-Invariant-w0, FAN/IB-RFF, WaveMLP, WiSigCNN |
| ManySig | 5 | 5 | 0 | ASKNet, Cai-Domain-Invariant-w0, FAN/IB-RFF, WaveMLP, WiSigCNN |

TMC 和 Federated 各缺一个家族。ASKNet 的固定完整 cohort 保留，但不能计数：TMC 的 2/6 个源 fit 和 Federated 的 1/6 个源 fit 未通过逐类覆盖审查，结果为 G3=PENDING。其余种子没有替代失败种子。Shen TIFS22 Triplet 在 Federated 虽然完整六个方向/种子的源学习通过，但目标准确率仅 15.27%；这被保留为目标跨硬件泛化结果，不改用目标分数重训或排除。

本轮新补足的 TIFS22 家族包括原生 Triplet-CIS、LoRa 适配 WaveMLP 和作者 SimCLR 核心的集中式对比学习。ASKNet 的失败/待审查 cohort 和 FCN 的历史塌缩记录仍单独保留。

## 统一协议目标结果

表中数值均来自冻结目标评测或可信历史逐包输出的重新计算。Accuracy、Macro-F1 和最差 RX 用百分比；种子 SD 为百分点。TIFS22 的一行是同一物理 RX 的十个固定信道场景均值，不代表十个 RX。ManyRx/ManySig 按 CR、CRD 分列。家族即使 G3 失败也列出其结果。

### TMC

| 外部方法 | 论文家族 | Accuracy | Macro-F1 | Seed SD | 最差 RX | G1/G2/G3/G4/G5 |
|---|---|---:|---:|---:|---:|---|
| Ma | ma_siamese | 95.89 | 95.69 | 1.03 | 91.52 | PASS_WITH_DISCLOSED_ADAPTATION/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |
| Shen-DANN | shen_tmc2024 | 94.21 | 94.05 | 0.22 | 88.42 | PASS_WITH_DISCLOSED_ADAPTATION/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |
| Shen-CE | shen_tmc2024 | 93.53 | 93.35 | 0.27 | 85.82 | PASS_WITH_DISCLOSED_ADAPTATION/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |
| Shen-TIFS22-Triplet-CIS | shen_tifs22_triplet | 88.02 | 87.74 | 0.25 | 79.03 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |
| ASKNet-LoRa-Paper | asknet | 75.45 | 72.53 | 15.31 | 62.45 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PENDING/PASS/PASS |
| IB-RFF | ibrff | 73.53 | 72.43 | 2.28 | 63.45 | PASS_WITH_DISCLOSED_ADAPTATION/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |
| FAN | ibrff | 72.55 | 71.31 | 2.78 | 62.25 | PASS_WITH_DISCLOSED_ADAPTATION/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |
| ASKNet | asknet | 65.09 | 63.00 | 22.04 | 58.90 | PASS_WITH_DISCLOSED_ADAPTATION/PASS_WITH_DISCLOSED_ADAPTATION/FAIL/PASS/PASS |
| Shen-Length-Versatile-CNN | shen_length_versatile | 59.50 | 56.30 | 26.22 | 49.73 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/FAIL/PASS/PASS |

### TIFS22

| 外部方法 | 论文家族 | Accuracy | Macro-F1 | Seed SD | 最差 RX | G1/G2/G3/G4/G5 |
|---|---|---:|---:|---:|---:|---|
| Ma-Spec-Siamese | ma_siamese | 76.84 | 75.14 | 18.19 | 76.84 | PASS_WITH_DISCLOSED_ADAPTATION/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |
| Federated-Centralized-Contrastive | federated_contrastive | 74.34 | 74.41 | 8.14 | 74.34 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |
| Shen-TIFS22-Triplet-CIS | shen_tifs22_triplet | 65.66 | 64.17 | 0.44 | 65.66 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |
| IB-RFF | ibrff | 59.40 | 57.05 | 2.85 | 59.40 | PASS_WITH_DISCLOSED_ADAPTATION/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |
| FAN | ibrff | 56.13 | 53.50 | 2.86 | 56.13 | PASS_WITH_DISCLOSED_ADAPTATION/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |
| Ma-Siamese-NativeValidation | ma_siamese | 49.68 | 45.69 | 44.61 | 49.68 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/FAIL/PASS/PASS |
| ASKNet-LoRa-Paper | asknet | 33.53 | 25.32 | 14.65 | 33.53 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PENDING/PASS/PASS |
| WaveMLP-LoRa-Unified | wavemlp | 10.61 | 3.04 | 0.11 | 10.61 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |
| Shen-Length-Versatile-CNN | shen_length_versatile | 10.00 | 1.82 | 0.00 | 10.00 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/FAIL/PASS/PASS |

### Federated

| 外部方法 | 论文家族 | Accuracy | Macro-F1 | Seed SD | 最差 RX | G1/G2/G3/G4/G5 |
|---|---|---:|---:|---:|---:|---|
| Shen-CE-common-band | shen_tmc2024 | 86.27 | 85.59 | 0.67 | 85.21 | PASS_WITH_DISCLOSED_ADAPTATION/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |
| Ma-SingleRX | ma_siamese | 36.54 | 29.93 | 4.48 | 10.00 | PASS_WITH_DISCLOSED_ADAPTATION/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |
| ASKNet-LoRa-Paper | asknet | 24.53 | 16.92 | 1.77 | 16.47 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PENDING/PASS/PASS |
| IB-RFF | ibrff | 23.89 | 17.06 | 1.78 | 10.00 | PASS_WITH_DISCLOSED_ADAPTATION/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |
| FAN | ibrff | 23.86 | 16.79 | 2.73 | 10.00 | PASS_WITH_DISCLOSED_ADAPTATION/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |
| Shen-TIFS22-Triplet-CIS | shen_tifs22_triplet | 15.27 | 8.40 | 4.34 | 10.06 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |
| Shen-Length-Versatile-CNN | shen_length_versatile | 10.00 | 1.82 | 0.00 | 10.00 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/FAIL/PASS/PASS |

### ManyRx — CR

| 外部方法 | 论文家族 | Accuracy | Macro-F1 | Seed SD | 最差 RX | G1/G2/G3/G4/G5 |
|---|---|---:|---:|---:|---:|---|
| ASKNet | asknet | 91.19 | 89.23 | 0.12 | 72.28 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS_WITH_ARCHIVE_LIMITATION |
| WaveMLP | wavemlp | 90.83 | 88.85 | 0.23 | 70.18 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS_WITH_ARCHIVE_LIMITATION |
| IB-RFF | ibrff | 90.21 | 88.12 | 0.28 | 69.90 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS_WITH_ARCHIVE_LIMITATION |
| FAN | ibrff | 90.19 | 88.11 | 0.34 | 70.90 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS_WITH_ARCHIVE_LIMITATION |
| Cai-Domain-Invariant-w0 | cai_domain_invariant | 76.12 | 73.21 | 2.72 | 58.42 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |
| WiSigCNN | wisig_cnn | 60.87 | 57.57 | 4.88 | 39.02 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |

### ManyRx — CRD

| 外部方法 | 论文家族 | Accuracy | Macro-F1 | Seed SD | 最差 RX | G1/G2/G3/G4/G5 |
|---|---|---:|---:|---:|---:|---|
| ASKNet | asknet | 88.77 | 86.50 | 0.19 | 65.20 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS_WITH_ARCHIVE_LIMITATION |
| IB-RFF | ibrff | 88.07 | 85.86 | 0.88 | 67.16 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS_WITH_ARCHIVE_LIMITATION |
| WaveMLP | wavemlp | 88.05 | 85.61 | 0.35 | 68.96 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS_WITH_ARCHIVE_LIMITATION |
| FAN | ibrff | 87.55 | 85.26 | 0.80 | 65.40 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS_WITH_ARCHIVE_LIMITATION |
| Cai-Domain-Invariant-w0 | cai_domain_invariant | 72.21 | 69.06 | 2.51 | 46.90 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |
| WiSigCNN | wisig_cnn | 56.97 | 53.73 | 5.29 | 31.13 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |

### ManySig — CR

| 外部方法 | 论文家族 | Accuracy | Macro-F1 | Seed SD | 最差 RX | G1/G2/G3/G4/G5 |
|---|---|---:|---:|---:|---:|---|
| ASKNet | asknet | 94.43 | 94.27 | 0.49 | 91.36 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS_WITH_ARCHIVE_LIMITATION |
| WaveMLP | wavemlp | 92.72 | 92.47 | 0.33 | 83.67 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS_WITH_ARCHIVE_LIMITATION |
| IB-RFF | ibrff | 91.18 | 90.77 | 2.91 | 79.03 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS_WITH_ARCHIVE_LIMITATION |
| FAN | ibrff | 89.22 | 88.61 | 2.24 | 73.25 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS_WITH_ARCHIVE_LIMITATION |
| Cai-Domain-Invariant-w0 | cai_domain_invariant | 62.16 | 59.99 | 1.55 | 42.94 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |
| WiSigCNN | wisig_cnn | 59.23 | 57.76 | 1.42 | 38.94 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |

### ManySig — CRD

| 外部方法 | 论文家族 | Accuracy | Macro-F1 | Seed SD | 最差 RX | G1/G2/G3/G4/G5 |
|---|---|---:|---:|---:|---:|---|
| ASKNet | asknet | 93.48 | 93.15 | 0.11 | 82.92 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS_WITH_ARCHIVE_LIMITATION |
| IB-RFF | ibrff | 91.09 | 90.82 | 1.68 | 76.78 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS_WITH_ARCHIVE_LIMITATION |
| WaveMLP | wavemlp | 91.03 | 90.41 | 1.15 | 78.75 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS_WITH_ARCHIVE_LIMITATION |
| FAN | ibrff | 88.28 | 87.76 | 2.56 | 70.53 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS_WITH_ARCHIVE_LIMITATION |
| Cai-Domain-Invariant-w0 | cai_domain_invariant | 58.86 | 56.61 | 1.26 | 36.89 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |
| WiSigCNN | wisig_cnn | 57.43 | 55.85 | 1.63 | 36.03 | PASS/PASS_WITH_DISCLOSED_ADAPTATION/PASS/PASS/PASS |

## LoRa 补充训练源域审查

每行是一个固定论文方法/任务 cohort。`G3通过/登记`列完整保留种子；有一个种子待审查时，cohort 不进入覆盖数。准确率为源验证集；不是目标分数门槛。
- **Federated / ASKNet-LoRa-Paper**：0/3 G3 通过、0 待审查、0 失败；源验证 Accuracy 均值 —%，范围 —–—%。
- **Federated / ASKNet-LoRa-Paper**：0/3 G3 通过、0 待审查、0 失败；源验证 Accuracy 均值 —%，范围 —–—%。
- **TIFS22 / ASKNet-LoRa-Paper**：1/3 G3 通过、2 待审查、0 失败；源验证 Accuracy 均值 54.00%，范围 38.25–81.50%。
- **TMC / ASKNet-LoRa-Paper**：4/6 G3 通过、2 待审查、0 失败；源验证 Accuracy 均值 78.37%，范围 27.80–96.45%。
- **TIFS22 / Federated-Centralized-Contrastive**：3/3 G3 通过、0 待审查、0 失败；源验证 Accuracy 均值 81.83%，范围 76.50–90.25%。
- **Federated / Shen-TIFS22-Triplet-CIS**：0/3 G3 通过、0 待审查、0 失败；源验证 Accuracy 均值 —%，范围 —–—%。
- **Federated / Shen-TIFS22-Triplet-CIS**：0/3 G3 通过、0 待审查、0 失败；源验证 Accuracy 均值 —%，范围 —–—%。
- **TMC / Shen-TIFS22-Triplet-CIS**：6/6 G3 通过、0 待审查、0 失败；源验证 Accuracy 均值 95.38%，范围 93.95–96.15%。
- **TIFS22 / WaveMLP-LoRa-Unified**：3/3 G3 通过、0 待审查、0 失败；源验证 Accuracy 均值 90.58%，范围 90.50–90.75%。

LoRa 补充队列异常文件：0。完整逐 seed 源指标、曲线、训练轮数、配置与检查点哈希见 `SOURCE_TRAINING_QUALIFICATION.csv`、`LORA_SUPPLEMENT_REGISTRATION.json` 和 execution archive。

## 训练量、数据与冻结确认

- 既有主登记队列：42/42 fits 完成。LoRa 补充队列：33/33 完成。Cai：25/25（含原生均衡诊断），其中固定 w0 正式统一协议 24 fits。
- WiSig 历史记录：96 个 fit 有可追溯曲线/预测并完成指标复算；本地未找到权重的 96 个均已单独披露，未重做目标推理。
- HStem/A2/FR、数据划分与既有保护 RX 结果保持冻结；本轮未重新读取保护 IQ、未新增 HStem fit。保护结果只做封存哈希确认。
- 原生 Cai 均衡重建 81.194%，相对发表值差 -11.306 pp；作者精确 RX/抽包映射未公开。这是辅助诊断，不是统一协议通过条件。

## 计算量与复现文件

推理计时使用本机 NVIDIA GeForce RTX 4060 Laptop GPU、FP32、TF32 关闭；每个新完成模型 batch 1/128、5 次预热与 20 次计时。历史 WiSig 只有已归档分数且权重缺失，因此没有伪造重放计时。计时边界包含 host-device 拷贝、原生前端与适用时的源域 KNN。

| 文件 | 内容 |
|---|---|
| `BASELINE_PAPER_REGISTRY.csv` | DOI、官方仓库、论文家族与固定源码证据 |
| `FINAL_EXTERNAL_RESULTS.csv` | 逐任务/方法完整 Acc、Macro-F1、Seed SD、最差 RX 与 G1–G5 |
| `SOURCE_TRAINING_QUALIFICATION.csv` | 全部源 fit、逐类诊断、曲线与 G3 判定依据 |
| `FAMILY_COVERAGE.csv` / `EXTERNAL_COMPLETION_CHECK.json` | 独立家族覆盖和机器验收状态 |
| `NATIVE_REPRODUCTION.csv` / `NATIVE_REPRODUCTION_CAI.csv` | 原生重建辅助证据；发表分数不作硬门槛 |
| `MODEL_COST_ACCOUNTING.csv` | 实际前向参数量与神经层 MAC；逐层排除项有说明 |
| `INFERENCE_COSTS.csv` | RTX 4060 batch 1/128 延迟、吞吐和峰值显存 |
| `HISTORICAL_WIFI_ACCEPTANCE_v3.csv` / `HISTORICAL_LORA_ACCEPTANCE_v3.csv` | 历史预测/归档权重复用资格与限制 |
| `FINAL_ACCEPTANCE_CHECKLIST.csv` | 12 项整体实验验收 PASS/FAIL/PENDING 快照 |
| `FINAL_EXTERNAL_AUDIT.zh-CN.md` | 中文执行摘要 |

- 验收项 `data_integrity`：**PASS** — Frozen manifests and original source/target provenance verified for reviewed cohorts; pending new fits remain in the coverage ledger。
- 验收项 `data_isolation`：**PASS** — New source train/validation IDs checked disjoint; every new target cohort requires a complete source seal。
- 验收项 `baseline_implementation`：**PASS_WITH_DISCLOSED_ADAPTATION** — Core cross-framework/loss/operator checks and necessary unified-protocol adaptations documented; no published-accuracy gate。
- 验收项 `source_training`：**PENDING** — Qualifying methods require reviewed source training; finite-budget failed candidates remain disclosed and never use a best seed to replace a full cohort。
- 验收项 `fair_comparison`：**PASS** — Historical targets/ordered label ledgers and available packet rows verified; native equalized Cai stays separate from fixed w0。
- 验收项 `weight_completeness`：**PASS_WITH_ARCHIVE_LIMITATION** — Available weights archived; trusted historical configs/logs/predictions retained with missing weights disclosed. Missing weights alone do not require refits.。
- 验收项 `metrics`：**PASS** — Fixed-class metrics recomputed from preserved WiSig scores, sealed LoRa logits and new predictions; all failed seeds retained。
- 验收项 `model_metadata`：**PENDING** — Actual forward counts for new native models; all historical model metadata not yet fully audited。
- 验收项 `inference_cost`：**PENDING** — Wait for training workers to exit before identical-device inference measurement。
- 验收项 `independent_families`：**FAIL** — Five independent qualified paper families required in every entry。
- 验收项 `protected_confirmation`：**PASS** — Reuse and hash-verify the already completed confirmation; no protected IQ reread。
- 验收项 `reproducibility_archive`：**PENDING** — Task code/results pushed; complete local execution archive and upload follow worker completion。

**科研验收当前未完成**：TMC 与 Federated 尚未达到五个独立且 G1–G5 合格家族；不能将源域未过审的 ASKNet cohort 或同一论文变体用于补数。所有结果和失败配置均保留。
