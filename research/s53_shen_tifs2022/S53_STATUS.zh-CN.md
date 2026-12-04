# S53 执行状态

**当前范围为八种方法、三个种子，共24阶段。ASKNet已按作者明确指示移出当前训练和评价。**

**24/24阶段训练与封存完成，十场景统一评价于2026-12-04 19:42:13完成。** 已核验240份预测、480,000次判决、188,093次优化更新和3125个epoch，主指标与混淆矩阵独立复算一致。详细结果见 [S53_RESULTS.zh-CN.md](S53_RESULTS.zh-CN.md)，固定CFO及实测成本见 [S53_DIAGNOSTICS.zh-CN.md](S53_DIAGNOSTICS.zh-CN.md)。本轮HStem为92.105±8.565%，相对FR平均+4.558pp；存在明显种子波动及外部基线源域收敛失败，保留所有结果，不作全面SOTA结论。

2026-12-04 19:04 按作者指示恢复执行。已核验11组完成结果及全部权重封存摘要；Ma seed5103的最近有效断点完成83轮，从第84轮继续。恢复权重、优化器、随机数状态和源验证最优状态；原训练配置、数据、种子及24阶段范围不变。旧日志及恢复前断点已保存到 `D:/crossatten/.execution-s53/logs/resume_20261204_190451/`，恢复记录为 `evidence/S53_RESUME_20261204_190451.json`。此前预计完成时间不包含本次中断时段。

保留 HStem、CM-LP-FR、Long-Patch、Ma Spec+Siamese、Shen-CIS-CE、FAN、IB-RFF、WaveMLP-adapted。总更新上限294,540；21次随机初始化与IB-RFF的三次第二阶段。原始27阶段登记保留为历史，当前范围见 `evidence/S53_SCOPE_AMENDMENT.json` 与 `evidence/S53_ACTIVE_MATRIX.csv`。

切换队列时已核验并保留 HStem 的三个已完成种子及 CM-LP-FR seed5101，共四组封存权重。CM-LP-FR seed5102 保存到第93个完整epoch，随后从第94轮继续；没有重跑已完成阶段。断点、优化器、随机数状态及保留任务的源验证选模、增强、超参数均不变。

范围调整发生在ASKNet正式训练和本轮目标预测之前，依据为作者的既有基线评估与范围偏好。旧日志、原登记及ASKNet合成技术检查保留；不据本轮未产生的目标准确率作结论。

11份HDF5共有24,000个唯一输入，无源／目标重复包；包级划分为3,600训练、400源验证和20,000目标测试。实际数据与包清单保持冻结。ZIP的SHA-256为 `40135faee9b4e51e3621934f5de183b7ac819b55bc25fe79bc8ab7e719359176`。

当前运行入口是 `autorun_active.py`。它先执行 `active_protocol.py`，核验全部24阶段封存后才执行 `evaluate_active.py` 的十场景统一评价。实时状态为 `evidence/S53_EXECUTION_STATUS.json`；新日志为 `D:/crossatten/.execution-s53/S53_ACTIVE.stdout.log` 和 `S53_ACTIVE.stderr.log`。旧 `S53_FORMAL.stdout.log` 保留为范围调整前日志。

当前论文与既有实验结果不变；未访问受保护的六台Shen TMC 2024 RX。具体完成数以各阶段 `result.json` 和当前封存文件为准。
