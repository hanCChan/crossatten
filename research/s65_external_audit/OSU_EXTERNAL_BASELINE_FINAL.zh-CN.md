# OSU 外部基线补充实验结果

本报告记录 S50/S51 单 B210 跨位置协议下新增的四种外部方法。四种方法均完成固定种子 5101、5102、5103 的训练，共 12/12 个 fit；源域训练和验证记录通过封存检查后才进行目标推理。新增基线的三位置预测与复用的 HStem-A2、FR、Long-Patch、Ma 预测合并为 28,800 条逐包记录，包、标签、位置和种子核验通过。

协议固定为 4,000 个训练包、400 个源验证包，以及室内、室外、办公室各 400 个目标包。目标数据没有用于选模或调参。OSU 上现在有五个外部方法配置：Ma-Spec-Siamese、Shen-TIFS22-Triplet-CIS、FAN、IB-RFF、Federated-Centralized-Contrastive。FAN 与 IB-RFF 是两个方法配置、同一个论文家族，因此合计五个配置、四个独立论文家族。

下表的总体指标是三个位置等权平均；每个位置的数值是三个种子的平均值。`Accuracy / Macro-F1` 均以百分比表示，种子 SD 是三种子的样本标准差，以百分点表示。

| 方法 | 室内 Acc / F1 | 室外 Acc / F1 | 办公室 Acc / F1 | 总体 Acc / F1 | Acc / F1 种子 SD |
|---|---:|---:|---:|---:|---:|
| HStem-A2（复用） | 100.000 / 100.000 | 96.333 / 96.252 | 82.750 / 78.440 | 93.028 / 91.564 | 1.262 / 1.517 |
| A2-FR（复用，对照） | 100.000 / 100.000 | 96.250 / 96.163 | 85.167 / 81.945 | 93.806 / 92.703 | 2.196 / 2.630 |
| A2-Long-Patch（复用，对照） | 99.917 / 99.917 | 93.667 / 93.025 | 92.167 / 91.055 | 95.250 / 94.665 | 2.376 / 2.948 |
| Ma-Spec-Siamese（复用） | 93.917 / 93.065 | 83.250 / 79.169 | 92.667 / 92.710 | 89.944 / 88.315 | 2.551 / 3.123 |
| Shen-TIFS22-Triplet-CIS | 96.500 / 96.487 | 81.500 / 78.086 | 90.500 / 90.334 | 89.500 / 88.302 | 1.158 / 1.410 |
| FAN | 90.000 / 86.667 | 70.417 / 60.837 | 88.417 / 85.869 | 82.944 / 77.791 | 0.268 / 0.502 |
| IB-RFF | 95.417 / 95.352 | 71.417 / 62.562 | 94.750 / 94.898 | 87.194 / 84.271 | 2.688 / 2.044 |
| Federated-Centralized-Contrastive | 99.333 / 99.332 | 87.417 / 86.141 | 96.917 / 96.914 | 94.556 / 94.129 | 1.337 / 1.474 |

集中式对比学习在本协议下取得 94.556% Accuracy，高于 HStem-A2 的 93.028%；Long-Patch 对照为 95.250%。这些结果按实测保留，不按原论文发表准确率筛选，也没有对 HStem 或既有基线重训。

| 方法 | 参数量 | Conv/Linear MAC/包 | batch=1 p50 / p95 (ms) | batch=1 包/秒 | batch=128 p50 / p95 (ms) | batch=128 包/秒 |
|---|---:|---:|---:|---:|---:|---:|
| HStem-A2 | 133,690 | 94,765,696 | 1.850 / 2.111 | 540.6 | 15.795 / 16.901 | 8,103.9 |
| A2-FR | 134,190 | 94,765,696 | 2.059 / 2.224 | 485.8 | 32.379 / 33.605 | 3,953.1 |
| A2-Long-Patch | 138,346 | 55,214,720 | 1.958 / 3.673 | 510.8 | 13.025 / 13.940 | 9,826.9 |
| Ma-Spec-Siamese | 13,935,882 | 295,819,776 | 2.505 / 2.734 | 399.2 | 30.751 / 31.496 | 4,162.5 |
| FAN | 310,481 | 9,234,816 | 1.177 / 1.278 | 849.5 | 1.765 / 1.942 | 72,504.8 |
| IB-RFF | 310,481 | 9,234,816 | 1.226 / 1.501 | 815.4 | 1.661 / 1.976 | 77,078.3 |
| Federated-Centralized-Contrastive | 793,354 | 2,823,520 | 0.666 / 0.690 | 1,501.4 | 2.254 / 2.688 | 56,794.2 |
| Shen-TIFS22-Triplet-CIS | 12,458,496 | 280,273,824 | 44.794 / 46.790 | 22.3 | 76.650 / 81.834 | 1,669.9 |

效率是在 RTX 4060 Laptop GPU、FP32、TF32 关闭条件下，以合成设备驻留 IQ 测得；包含方法注册的确定性前端。MAC 只统计 Conv/Linear 模块，不包含 FFT/STFT、注意力矩阵乘、归一化、池化和 KNN，因此是明确限定范围的神经网络 MAC，不代表全部运算量。Triplet-CIS 延迟包含 CIS 前端和 CPU 端源样本 KNN 预测。

此前 S65 的 Triplet-CIS 记录约为 4.32 ms（TIFS22 检查点、解码主机 IQ 到主机概率的测量路径）；本次 OSU 架构测量为 44.79 ms。两次测量使用的检查点、输入驻留方式和计时实现不同，不能据此直接比较速度或推断单一算子造成差异。本报告只把本次统一合成输入测得的 OSU 数据列为该表结果。

完整的逐种子、逐位置指标见 [OSU_EXTERNAL_PER_SEED.csv](results/OSU_EXTERNAL_PER_SEED.csv)，逐位置汇总、参数量、MAC 和双批量效率见 [OSU_FINAL_METHOD_RESULTS.csv](results/OSU_FINAL_METHOD_RESULTS.csv)。逐包预测和封存文件分别为 [OSU_EXTERNAL_PREDICTIONS.csv](results/OSU_EXTERNAL_PREDICTIONS.csv)、[OSU_EXTERNAL_FITS_SEAL.json](results/OSU_EXTERNAL_FITS_SEAL.json)、[OSU_EXTERNAL_EVALUATION_SEAL.json](results/OSU_EXTERNAL_EVALUATION_SEAL.json) 与 [OSU_FINAL_COMPARISON_SEAL.json](results/OSU_FINAL_COMPARISON_SEAL.json)。

## 五个独立数据集与八项任务

OSU 补充后，五个独立数据集、六个评测条目和八项任务的外部方法配置数量均达到每条目至少五种。WiSig 仍是一个独立数据集，ManyRx 与 ManySig 是两个评测条目，各含 CR 与 CRD 两项任务。

| 独立数据集 | 评测条目 / 任务 | HStem Accuracy (%) | 最强外部配置 / Accuracy (%) | 外部配置数 | 独立家族数 |
|---|---|---:|---|---:|---:|
| Shen TMC 2024 | TMC / CR | 98.628 | Ma / 95.890 | 6 | 4 |
| Shen TIFS 2022 | TIFS22 / Channel | 92.103 | Ma-Spec-Siamese / 76.838 | 6 | 5 |
| Shen Federated TIFS 2024 | Federated / CR | 88.611 | Shen-CE-common-band / 86.272 | 5 | 4 |
| OSU LoRa | OSU / 单 B210 跨位置 | 93.028 | Federated-Centralized-Contrastive / 94.556 | 5 | 4 |
| WiSig | ManyRx / CR | 92.911 | ASKNet / 91.187 | 6 | 5 |
| WiSig | ManyRx / CRD | 89.453 | ASKNet / 88.770 | 6 | 5 |
| WiSig | ManySig / CR | 95.780 | ASKNet / 94.428 | 6 | 5 |
| WiSig | ManySig / CRD | 94.347 | ASKNet / 93.484 | 6 | 5 |

可复用的数据表见 [FINAL_EIGHT_TASK_SUMMARY.csv](results/FINAL_EIGHT_TASK_SUMMARY.csv) 和更新后的 [FINAL_METHOD_COUNT_RECONCILIATION.csv](results/FINAL_METHOD_COUNT_RECONCILIATION.csv)。
