# S65+ 外部基线原生复现审计与补全

状态：**INCOMPLETE_EXTERNAL_QUALIFICATION**。本地固定队列已完成 42/42 个 fit。

HStem、A2、FR、既有划分及历史结果冻结。采用最新用户规定的G1适用性、G2实现正确性、G3训练充分性、G4公平评价、G5可复现性。原论文分数及原协议重建均为辅助参考，不作硬性门槛；可信历史预测/配置/曲线可以在披露权重缺失后复用。

| 评测条目 | 旧资格家族数上限 | 本轮 G1–G5 已确认 | 最低要求 | 状态 |
|---|---:|---:|---:|---|
| TMC | 3 | 3 | 5 | PENDING |
| TIFS22 | 2 | 2 | 5 | PENDING |
| Federated | 3 | 3 | 5 | PENDING |
| ManyRx | 3 | 4 | 5 | PENDING |
| ManySig | 3 | 4 | 5 | PENDING |

Cai原生均衡6:6重建：81.194%，相对发表92.5%为-11.306pp。此差异仅作辅助诊断，不作为G2实现正确性或统一协议资格的阻塞条件。512/256维MSE蒸馏与CORAL核验继续有效。固定w0适配已完成6/24个fit，继续执行；原生均衡结果单列Published/Native Reference。

历史WiSig审计覆盖96个fit配置：均有有限数值的训练曲线和CR/CRD预测，已从归档分数重算统一类别Macro-F1与混淆矩阵。在记录路径和本机对应目录中，有96个fit未找到训练权重，不能将历史分数或作者预训练权重冒充这些已训练模型的完整封存材料。

FCN源域短诊断共6次（3种子×学习率0.001/0.0001，各5轮），六次源验证均为10%。降低学习率尚未解除失败，不能据此宣称已修复，也未按此配置盲目重跑完整cohort。短诊断不计入合格fit。

仅因历史权重缺失而启动的48次WiSig恢复队列已按最新用户要求停止；已完成5次及未完成检查点保留，不拼接替换历史完整cohort。历史WaveMLP ManySig J5/K32是明确披露的适配，不能仅因论文采用J4/K16就判定方法无效或强制重训。

FAN/IB-RFF、Shen CE/DANN、Ma 各变体各按一个论文家族计数。最终五条目来自四个原始数据集；项目第五个原始数据集 OSU 的历史材料保留，本轮不新增 HStem 实验。

## 已有实现核验

Shen TIFS22 已独立实现 STFT256、hop128、round 裁剪、102×62 CIS、512 维 ResNet/L2、Triplet0.1、RMSprop 和 KNN15。前端直接对照作者 SciPy；网络及优化器直接对照 TensorFlow。详见 `evidence/ENGINEERING.json`。

历史 S65“原生修复”仍使用128点前端且缩短训练，保留失败记录，不作为合格 TIFS22 原方法。新队列保持1000轮上限及20轮早停；不使用目标域选模。

## 待完成审计

Ma 的三个源验证种子为75.75%、10.00%、99.75%，完整cohort未通过；十场景评价保留全部三个种子，有限修复停止。96个WiSig与75个LoRa历史源fit已完成复核；Cai固定24次w0和新登记33次LoRa缺口实验继续。作者精确物理RX/抽包映射未发布，原生均衡重建只作辅助；不追逐发表分数，不重开保护RX。ASA不作为本轮凑数方法。

## 证据文件

- `BASELINE_PAPER_REGISTRY.csv`：论文、DOI、仓库和固定提交。
- `NATIVE_REPRODUCTION.csv`：原协议验证，未提取的发表值留空。
- `SOURCE_TRAINING_QUALIFICATION.csv`：全部种子和源域资格。
- `FINAL_EXTERNAL_RESULTS.csv`：历史与本轮结果及G1–G5状态；旧口径保留在legacy字段。
- `FAMILY_COVERAGE.csv` 与 `EXTERNAL_COMPLETION_CHECK.json`：独立家族覆盖及验收。

**尚未达到每条目五个独立合格家族，不能宣布外部基线补全或科研验收完成。**
