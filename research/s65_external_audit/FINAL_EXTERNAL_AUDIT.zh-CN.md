# S65+ 外部基线原生复现审计与补全

状态：**INCOMPLETE_EXTERNAL_QUALIFICATION**。本地固定队列已完成 41/42 个 fit。

HStem、A2、FR、既有数据划分及历史结果冻结。旧资格仅表示未完全塌缩，不能证明强基线复现合格。历史指标原样披露；只有适用且 G1–G4 证据齐全的独立论文家族计数。

| 评测条目 | 旧资格家族数上限 | 本轮 G1–G4 已确认 | 最低要求 | 状态 |
|---|---:|---:|---:|---|
| TMC | 3 | 0 | 5 | PENDING |
| TIFS22 | 2 | 0 | 5 | PENDING |
| Federated | 3 | 0 | 5 | PENDING |
| ManyRx | 3 | 0 | 5 | PENDING |
| ManySig | 3 | 0 | 5 | PENDING |

FAN/IB-RFF、Shen CE/DANN、Ma 各变体各按一个论文家族计数。最终五条目来自四个原始数据集；项目第五个原始数据集 OSU 的历史材料保留，本轮不新增 HStem 实验。

## 已有实现核验

Shen TIFS22 已独立实现 STFT256、hop128、round 裁剪、102×62 CIS、512 维 ResNet/L2、Triplet0.1、RMSprop 和 KNN15。前端直接对照作者 SciPy；网络及优化器直接对照 TensorFlow。详见 `evidence/ENGINEERING.json`。

历史 S65“原生修复”仍使用128点前端且缩短训练，保留失败记录，不作为合格 TIFS22 原方法。新队列保持1000轮上限及20轮早停；不使用目标域选模。

## 待完成审计

Ma 的三个源验证种子为75.75%、10.00%、99.75%，完整cohort未通过；十场景评价保留全部三个种子。IB-RFF、ASKNet、WaveMLP 的完整历史训练和LoRa适配仍需审计。Cai 全文已取得，按等长特征分支及256维教师推导学生512维；两个损失均保留，官方逐输出及独立CORAL数值/梯度检查通过。先验证原生均衡6:6重建，再运行固定w0适配；作者精确物理RX/抽包映射未发布，原生重建不能冒充精确复现。ASA 尚未通过适用性审查。

## 证据文件

- `BASELINE_PAPER_REGISTRY.csv`：论文、DOI、仓库和固定提交。
- `NATIVE_REPRODUCTION.csv`：原协议验证，未提取的发表值留空。
- `SOURCE_TRAINING_QUALIFICATION.csv`：全部种子和源域资格。
- `FINAL_EXTERNAL_RESULTS.csv`：历史与本轮结果及 G0–G4 状态。
- `FAMILY_COVERAGE.csv` 与 `EXTERNAL_COMPLETION_CHECK.json`：独立家族覆盖及验收。

**尚未达到每条目五个独立合格家族，不能宣布外部基线补全或科研验收完成。**
