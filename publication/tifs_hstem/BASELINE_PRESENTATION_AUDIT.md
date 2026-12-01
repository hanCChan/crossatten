# 外部基线展示核验

主稿 Table IV 现完整展示 HStem 与七种外部配置，含 Native 和全部已完成的 Strict-IB 指标。Native 的八个均值、样本 SD、macro-F1、worst-RX 均直接来自冻结输入；未改动预测、评价协议或模型。最大均值的准确率、macro-F1、worst-RX 加粗，SD 不作为最优指标加粗。

| 配置 | Native accuracy (%) | macro-F1 (%) | worst-RX (%) |
|---|---:|---:|---:|
| Gul Federated | 42.725 | 37.311 | 33.883 |
| ASKNet | 65.092 | 62.995 | 58.900 |
| FAN | 72.555 | 71.309 | 62.250 |
| IB-RFF | 73.533 | 72.427 | 63.450 |
| Shen-CE | 93.535 | 93.347 | 85.817 |
| Shen-DANN | 94.208 | 94.047 | 88.417 |
| Spec+Siamese | 95.890 | 95.690 | 91.517 |
| HStem (Ours) | 97.333 | 97.325 | 93.683 |

Shen-CE 与 Shen-DANN 共享骨干；IB-RFF 从 FAN 初始化，因此表中是七种配置。Gul Federated 为统一低包预算的联邦适配，训练数据资源与原论文不同。ASKNet 的 95.48% 是原接收机/日期协议的单种子复训，仅列在补充材料原协议表，Native 保持 65.092%。

HStem 与 Spec+Siamese 的 1.443 pp 差值保留条件区间 [-0.565,3.353] pp，不宣称统计显著。六组配对 tokenizer 的 2.835 pp 属于独立的匹配结构评估，与 Native 的 97.333% 区分；匹配评估 HStem 为 97.335%。

baseline_values.csv 提供逐格核验数值。冻结来源：external、ma、gul_report，完整提交哈希见 EVIDENCE_SOURCES.json。未完成的 Strict-IB 使用横杠；没有填入原论文成绩。
