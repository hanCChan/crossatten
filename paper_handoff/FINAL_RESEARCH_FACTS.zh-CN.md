# 最终科研事实：TMC 论文重构交付

科研事实基线为 `2a5a3c496cd173c42a1bfbc2933526d15c1b6711`，分支 `exp/s65-final-experiment-acceptance`。本包面向 IEEE Transactions on Mobile Computing（TMC）；附件中的 TIFS 指向已由用户最新要求覆盖。本包整理事实与图表，不是正式英文论文。新增训练为零，未进行新模型推理或访问目标 IQ。

独立数据集为 Shen TMC 2024、Shen TIFS 2022、Shen Federated TIFS 2024、OSU LoRa、WiSig，共五个。ManyRx/ManySig 是同一 WiSig 数据集的两个子集；共六个评测条目、八项任务。TMC 是反复研究的开发数据，TIFS22 是同接收机跨信道任务，Federated 是两个单源硬件迁移方向而非联邦训练，OSU 是单 B210 跨位置，WiSig 提供 CR/CRD 扩展。

## 冻结主结果

| 数据集/任务 | HStem Acc | Macro-F1 | 种子 SD | FR Acc | ΔFR pp | 最强合格外部 | 外部 Acc | Δ外部 pp |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Shen TMC 2024 / CR | 98.628 | 98.624 | 0.090 | 97.888 | +0.740 | Ma | 95.890 | +2.738 |
| Shen TIFS 2022 / Channel | 92.103 | 92.007 | 8.555 | 87.547 | +4.557 | Ma-Spec-Siamese | 76.838 | +15.265 |
| Shen Federated TIFS 2024 / CR | 88.611 | 88.455 | 1.144 | 78.411 | +10.200 | Shen-CE-common-band | 86.272 | +2.339 |
| OSU LoRa / Location | 93.028 | 91.564 | 1.262 | 93.806 | -0.778 | Federated-Centralized-Contrastive | 94.556 | -1.528 |
| WiSig ManyRx / CR | 92.911 | 91.130 | 0.182 | 92.971 | -0.061 | ASKNet | 91.187 | +1.724 |
| WiSig ManyRx / CRD | 89.453 | 87.160 | 0.750 | 89.199 | +0.253 | ASKNet | 88.770 | +0.683 |
| WiSig ManySig / CR | 95.780 | 95.628 | 1.407 | 95.590 | +0.190 | ASKNet | 94.428 | +1.352 |
| WiSig ManySig / CRD | 94.347 | 94.009 | 1.721 | 95.016 | -0.669 | ASKNet | 93.484 | +0.863 |

所有指标单位为百分比；差值单位为百分点（pp）。三种子样本 SD 在每种子内先完成已登记的域/折平均，不是新接收机总体的置信区间。逐条结果、最差域及方法资格见 `FINAL_EXPERIMENT_RESULTS.csv`；没有报告的指标保留空白，原因见 `data/UNREPORTED_FIELDS.csv`。各任务的最差 RX、最差信道、最差方向、最差位置不视为同一种统计量。

HStem 高于最强合格本地外部方法的任务为 7/8，高于等计算 FR 的任务为 5/8。OSU、ManyRx CR 和 ManySig CRD 的负结构差异必须保留。比较对象是本地固定协议下合格方法配置，不能推广为所有发表协议上的 SOTA。TIFS22 HStem SD 为 8.555 pp；原发表 Ma 的异协议参考值与本地结果必须分列。

## 方法配置与论文家族

- TMC：6 种外部配置，4 个独立家族；FAN; IB-RFF; Ma; Shen-CE; Shen-DANN; Shen-TIFS22-Triplet-CIS
- TIFS22：6 种外部配置，5 个独立家族；FAN; Federated-Centralized-Contrastive; IB-RFF; Ma-Spec-Siamese; Shen-TIFS22-Triplet-CIS; WaveMLP-LoRa-Unified
- Federated：5 种外部配置，4 个独立家族；FAN; IB-RFF; Ma-SingleRX; Shen-CE-common-band; Shen-TIFS22-Triplet-CIS
- ManyRx：6 种外部配置，5 个独立家族；ASKNet; Cai-Domain-Invariant-w0; FAN; IB-RFF; WaveMLP; WiSigCNN
- ManySig：6 种外部配置，5 个独立家族；ASKNet; Cai-Domain-Invariant-w0; FAN; IB-RFF; WaveMLP; WiSigCNN
- OSU：5 种外部配置，4 个独立家族；FAN; Federated-Centralized-Contrastive; IB-RFF; Ma-Spec-Siamese; Shen-TIFS22-Triplet-CIS

FR、Long-Patch 是内部对照，不计外部方法。CE/DANN 共享论文来源，FAN/IB-RFF 同属一个家族。`tables/METHOD_COUNTS.csv` 保留原资格清单及被排除的方法；所有失败/待定种子仍在事实表与资格证据中。

## 证据读取顺序

1. `FINAL_EXPERIMENT_RESULTS.csv` 和 `data/EIGHT_TASK_COMPARISON.csv`：完整结果与主要对照。
2. `SOURCE_INDEX.json`：源文件、SHA-256、基线 commit，以及文件是否与该 commit 字节一致。
3. `FIT_PROVENANCE_INDEX.csv`：训练登记/封存、权重哈希及历史可用性；该索引含重叠来源，行数不是独立训练次数。
4. `PREDICTION_FILE_INDEX.csv`：实际预测容器及摘要，未访问 IQ、未重复推理。索引容器数与一次预测事件数不可互换。
5. `sources/`：可供 Claude 直接读取的原 CSV、JSON、代码、报告与当前稿件快照。大型权重由已有 Release 提供，包内不复制原始 IQ。

最终核心 HStem/FR 为 S61 的 78 个封存 fit，加 OSU S51-C 的 6 个 HStem/FR fit，共 84 个；OSU 的 3 个 Long-Patch 和 6 个 no-CFO fit 单独计数。S65 对此前 78 个核心 fit 和 74 个保护确认产物有哈希验收记录；这不等同于本包重新执行全部训练或全部推理。
