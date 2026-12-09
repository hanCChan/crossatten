# S65 最终收尾核验

> **快照说明（2026-12-09）：** 本文原始正文形成于 OSU 补充训练前，文中的“五个评测条目”和“OSU 尚有缺口”是当时状态。OSU 四种新增方法现已完成 12/12 次训练并封存；当前结果以 [OSU 外部基线最终报告](OSU_EXTERNAL_BASELINE_FINAL.zh-CN.md)、[八项任务总表](results/FINAL_EIGHT_TASK_SUMMARY.csv) 和更新后的方法数量表为准。当前覆盖五个独立数据集、六个评测条目、八项任务；OSU 有五种方法配置、四个独立论文家族。本文其余历史审查记录仍保留原状。

## 验收口径与外部方法数量

按本轮明确采用的口径——每个评测条目至少五种合格的外部方法配置——五个条目均达标。资格以当前 G0–G5 审查为准，不使用原论文发表准确率门槛。独立论文家族另行计数，不能把同一家族中的多个配置当成多篇论文。

| 评测条目 | 合格方法配置 | 独立论文家族 | 配置数要求 | 五家族旧口径 |
|---|---:|---:|---|---|
| TMC | 6 | 4 | 通过 | 差 1 |
| TIFS22 | 6 | 5 | 通过 | 通过 |
| Federated | 5 | 4 | 通过 | 差 1 |
| ManyRx | 6 | 5 | 通过 | 通过 |
| ManySig | 6 | 5 | 通过 | 通过 |

配置名称与家族 ID 已逐项导出到 [FINAL_METHOD_COUNT_RECONCILIATION.csv](results/FINAL_METHOD_COUNT_RECONCILIATION.csv)。FAN 与 IB-RFF 分作两个方法配置、计作一个 IBRFF 家族；Shen-CE 与 Shen-DANN 分作两个配置、计作一个 Shen TMC 2024 家族。TMC 和 Federated 的家族数缺口仍如实保留。原有 [EXTERNAL_COMPLETION_CHECK.json](results/EXTERNAL_COMPLETION_CHECK.json) 是按五个独立家族验收的旧检查，因此仍报告 INCOMPLETE；这里没有改写它，也没有用配置数冒充家族数。

## ASKNet 源训练审查

ASKNet-LoRa-Paper 有五个源验证记录处于 G3 Pending：本轮指定的三个种子，以及资格台账中另外两个 TIFS22 种子。五条曲线均已检查，结果见 [ASKNET_SOURCE_TRAINING_REVIEW.csv](results/ASKNET_SOURCE_TRAINING_REVIEW.csv) 和 [ASKNET_FINAL_SOURCE_REVIEW.json](evidence/ASKNET_FINAL_SOURCE_REVIEW.json)。它们均在选中轮次后继续训练 20 轮并按 patience 停止；训练目标有限且低于首轮，源验证 CE 也低于首轮后达到最低点，但五个种子的最小类别召回仍为零。指定的三个种子数据如下：

| 评测条目 / fold / seed | 源验证 Acc | Macro-F1 | 选中 / 完成轮次 | 源验证 CE：首轮 → 最低 → 末轮 |
|---|---:|---:|---:|---:|
| TMC / 0 / 201 | 27.80% | 17.12% | 3 / 23 | 2.28980 → 1.61884 → 1.63449 |
| TMC / 1 / 202 | 64.30% | 57.54% | 34 / 54 | 2.29004 → 0.73004 → 1.57414 |
| Federated RTL→N210 / 0 / 202 | 58.25% | 56.43% | 30 / 50 | 2.30232 → 1.01355 → 2.08687 |

实现核查与曲线结果支持“训练流程执行正常，但这些种子在当前源域划分下有学习/类别覆盖不稳定性”的判断；单类零召回本身不足以证明代码错误。官方 ResCISNet 源码哈希与冻结登记一致。配置保留论文图 5 的八个频带候选、4095-mode 完整 QR Koopman 算子、Adam、交叉熵、验证损失平台学习率下降和 20 轮早停，最大预算 200 轮。矩阵结合律优化的值误差为 4.97×10⁻¹⁶、梯度误差为 4.03×10⁻¹⁴；独立预检确认前向、梯度及 LSG/SKO 梯度有限且非零。

需披露两处论文与发布代码差异：论文表格配置使用 tau=1，而发布的 LoRa CLI 默认把 tau 从 5 退火至 0.1；本轮登记固定 tau=1，并由官方模型的 forward 默认值执行。论文公式描述软 Gumbel mask，而发布实现使用 hard straight-through Gumbel；本轮保留发布实现。五条 G3 仍为 Pending，ASKNet 未计入 LoRa 外部基线数量；未重训、未筛种子、未按目标域结果改动状态。许多 WiSig 条目中的 ASKNet 是单独通过资格的配置，不受上述 LoRa G3 状态替代。

## OSU 历史结果与缺口

OSU 仍需与当前五个评测条目区分：当前主表覆盖四个独立数据集；ManyRx 与 ManySig 是 WiSig 的两个评测子集。原项目五个独立数据集中的 OSU 没有进入最终 HStem-A2 主表。OSU 目录下有两个已完成的历史协议和一个未执行的 25 类新草案，三者不能互相替代或合并计数。

S49 旧版 22 类 Outdoor_DiffTx 外测已正式完成并经授权：24/24 fits、55,200 次登记更新、双向目标分类覆盖 22 类。HStem 双向均值为 27.40% 准确率、22.43% Macro-F1；Shen-CE-common-band 为 33.17%、29.71%，HStem 低 5.77 pp。CM-LP-FR 与 Long-Patch 分别为 23.51% 和 23.13%。这是完整的历史负结果，必须保留。该协议只有一种外部方法配置、一个独立外部家族；RX2 的 TX11 只有 4 包，低于预登记的 8 包标记线，但已保留且双向均有完整 22 类比较。封存预测指标复算通过，没有重复目标推理。

S50 是已获作者单独授权并完整封存的 OSU 跨位置历史实验。12/12 个 fit 完成，比较 HStem-MHA、两个架构控制以及一个外部方法 Ma-Spec-Siamese。三位置等权结果中，HStem 为 84.19% 准确率、79.01% Macro-F1；本地 Ma 为 89.94%、88.31%。因此它是一个真实且必须保留的历史负结果。S50 只有一个外部方法配置、一个独立外部论文家族；另外两行是控制结构，不应计成外部论文基线。

S50 HStem 与最终 A2 LoRa 模型的参数量均为 133,690，输入长度均为 8,192，数值结构规模相符；S50 的模型权重和冻结登记不同，使用 AWGN 0–50 dB 的历史训练配方，而最终模型采用冻结 A2 配方。因此 S50 能作为 OSU 历史实验报告，不能替代最终 A2 checkpoint 或声称已完成最终协议下的 OSU 外测。S50 的训练/验证包没有重叠，但有六个源训练与源验证角色来自相同采集记录的不同包，这一点保留在数据审查说明中。

较新的 S49 25 类 Outdoor_DiffTx 方案仍是未授权草案，正式 fit 为 0/24；RX1 TX10、RX1 TX19、RX2 TX18 的部分源训练/验证角色没有合格包，因而没有正式 25 类结果。合成接口测试不算模型训练或准确率。S49 22TX、S50 和 25 类草案的逐项范围及归档状态见 [OSU_SCOPE_AUDIT.csv](results/OSU_SCOPE_AUDIT.csv)。因此 OSU 有两个已授权、完整但协议不同的历史负结果；没有按最终 A2 协议完成的 OSU 外部基线比较，五方法配置要求在 OSU 上仍未满足。

## 模型元数据、效率与封存

冻结 HStem-A2 的实际前向核查记录已复制到 [FINAL_HSTEM_ACTUAL_MODEL_METADATA.json](evidence/FINAL_HSTEM_ACTUAL_MODEL_METADATA.json)，其父配置哈希与冻结的 FINAL_MODEL_CONFIG 一致，checkpoint 前后状态未改变。实测覆盖 TMC（133,690 参数、95,027,840 counted MAC、输入 8,192）、ManyRx（86,586 参数、5,268,096 MAC、输入 256）和 ManySig（86,326 参数、5,267,840 MAC、输入 256），含四层真实输入/输出尺寸。此 hook 核查范围是上述三个主干/波形实例，不把未实测的历史 checkpoint 声称为全部通过。

外部方法成本表有 15 个模型记录；其中 42 条推理测量覆盖 21 个数据集/方法组合，批大小 1 和 128，RTX 4060 Laptop GPU、FP32、TF32 关闭。最终 HStem 的效率表单独保存在 S61 结果中。缺少历史 checkpoint 的方法没有伪造重放时延；[FINAL_COST_MEASUREMENT_COVERAGE.csv](results/FINAL_COST_MEASUREMENT_COVERAGE.csv) 标明每项是否实测。MAC 统计范围不含所有逐元素与 FFT 运算；ASKNet 还明确不含稠密复数 QR/Koopman 运算，不能把这项 MAC 当作其完整算术量。实测推理延迟包含相应模型前向成本。

固定类别指标重算和保存预测审计通过。历史 WiSig 有 96 个本地权重文件未找到，已保存预测用于可复算指标；已登记的 48 个官方权重恢复 fit 中有 5 个完成。只披露权重缺失，没有因低分或缺少权重重跑全部旧方法。保护 RX 确认复用既有封存结果：74 个确认产物哈希已核验，保护 IQ 未打开，确认后没有重做推理。

12.5 GB S65 执行归档由 10 个独立可解压分卷组成，共 3,541 个有效载荷文件，不含原始 IQ 和优化器恢复状态。10 个分卷本地大小、SHA-256 和 ZIP CRC 均通过；唯一跨卷重复的是十份内容相同的 FILES.json。GitHub Release 已创建，分卷上传正在从本地 ZIP 恢复；附件全部上传并通过远端尺寸与 SHA-256 核验前，主归档状态不记为完成。S49 22TX ZIP 为 333 MB，包含 24 个已封存模型权重；S50 ZIP 为 174 MB，包含 12 个已封存模型权重。两包 CRC 和权重 SHA-256 均通过，均未包含原始 IQ，但仍只在本机、等待作为单独 GitHub 附件上传。不能把本地存在当作已上传。最新进度见 [FINAL_CLOSURE_STATUS.json](evidence/FINAL_CLOSURE_STATUS.json) 与 `GITHUB_ARCHIVE_STATUS.json`。

## 原始快照结论（OSU 补充前）

本节保留原始快照结论，仅用于还原当时状态。OSU 已不再是当前范围缺口，最终 OSU 结果及五数据集总表见本文开头链接的补充报告。ASKNet 的历史源域 G3 状态、S49 22TX 的 27.40% HStem 结果以及 S50 的历史结果仍按原记录保留。
