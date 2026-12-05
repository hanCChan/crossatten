# S57：固定S56参数的BN校准批次组成诊断

作者于2026-12-05提供BN校准顺序排查方案。先完成不新增训练的六组固定参数诊断，保留S56原负迁移结果与原论文。当前分支基准eb8a2b602962228404111c210133271028f2f181。

## 固定内容与唯一干预

六组S56 resume.pt存在，均完成40轮/2520更新，所选epoch均为40。恢复其中shadow、对应源数据与随机状态，不调用优化器、不更新参数、不改变源样本、模型、前端、EMA衰减率、batch128或校准内核。原epoch40候选作为固定比较对象，不重新选择epoch或排列种子。

先以原RX/TX分组连续顺序重新执行update_bn，要求复现原B checkpoint全部张量；再以CUDA Generator seed56056对同样8000源训练包生成唯一固定randperm，以该顺序逐128包校准（末批64）。每批索引聚集与x[perm].split(128)的数据内容相同。没有第二个排列候选或择优尝试。

新权重只允许BatchNorm running_mean/running_var/num_batches_tracked缓冲变化；全部可训练参数、其他缓冲、shadow及student保持逐张量一致。校准副本不需要梯度，仅调用S55/S56已冻结calibrated_ema_candidate和本环境PyTorch2.5.0 update_bn。

## 数据权限与冻结

每折只使用S56原8000源训练包进行校准。2000源验证包仅用于记录CE、准确率和混淆，不选排列或epoch。记录六组raw Student、未校准EMA、原有序校准EMA及新随机混合校准EMA的源验证统计；Student/未校准EMA不新增Dev评价。

按S56协议核验x/y/rows、冻结source split、checkpoint/resume/history和预测文件SHA-256。所有新访问记录写入.execution-s57，不改S56日志。Confirm四台及六台受保护RX始终拒绝读取。

六份新校准权重及源统计全部封存后，才在原相应Dev RX上评价新权重。原A、原B复用S56逐包预测，不重复或覆盖。Dev不是独立盲测，当前任务为历史条件下的机制诊断。固定排列、参数、六组列表及全部登记在读取新Dev结果前冻结。

## 分析与结果解释

比较新随机混合BN与原有序BN的RX等权准确率、Macro-F1、最差RX、逐折/种子/RX/TX召回及完整混淆矩阵。配对差值先平均同RX三种子，再对10台RX重采样10,000次，seed57057，区间条件于固定模型与历史RX。

另报告恢复比例(new_B-old_B)/(A-old_B)。将恢复至少50%原平均下降作为“解释大部分下降”的操作性定义，事前固定，只用于解读，不控制样本/参数/结果保留。即便恢复也不能说明全部W0差异都来自BN；若未恢复，不能证明AWGN、EMA或训练预算中的某一项是唯一原因。

核对每批RX/TX组成，区分纯组batch和单组占比至少75%的batch；不把附件约79%的主导组batch误写成79%纯单组batch。用S55冻结包ID清单与source split审计原WiSig校准批次组成，不重读WiSig IQ或评价新模型。

导出逐通道BN均值/方差、所有40轮Student与原EMA源CE/LR、源及Dev混淆矩阵。方差比描述缓冲变化，不把所有层的差异简单解释成混合总体方差被精确低估。update_bn使各层在train模式逐批前向，深层统计也受前层批内归一化影响；该干预考察整体校准批次组成。

## 交付与范围

交付中文诊断报告、所有新权重、固定排列、源/Dev逐包预测、完整统计、BN缓冲、可复现代码、独立PNG/PDF诊断图及S57_RESULTS.zip。诊断图为一般研究审阅用途，不作为已核验的期刊定稿，不替换已确认图形风格或主稿。

本轮新增训练及优化器更新均为0，不启动C1–C4大规模矩阵。先用本轮真实诊断判断后续对照是否必要；若问题仍未解释，只登记后续预算/AWGN方案，不自动依据Dev进行调参。保留所有正、负和混合结果。

依据：当前安装torch.optim.swa_utils.update_bn源码（随证据保存摘要）及[PyTorch v2.5.0官方实现](https://github.com/pytorch/pytorch/blob/v2.5.0/torch/optim/swa_utils.py)。
