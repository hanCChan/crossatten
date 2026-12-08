# S65+ 最终外部基线原生复现审计与补全

只处理外部基线；HStem、A2、FR、既有权重、数据划分和保护RX结果冻结。只使用本地RTX4060，不连接A100。

## 事实与验收

- 五条目：TMC、TIFS22、Federated、ManyRx、ManySig。项目仍为五个原始数据集；最终主表的五条目来自其中四个原始数据集。
- 每条目至少五个独立且适用的论文家族。FAN/IB-RFF、Shen CE/DANN以及Ma变体分别合并。内部消融不计入。
- G0只表示可运行；G1为核心实现证据，G2为原生复现或明确披露的充分替代证据，G3为充分源训练，G4为完整固定目标评价。Pending不自动转为Pass。
- 历史家族数3/2/3/3/3只是沿用旧资格的候选上限。本轮未完成严格审计的历史候选不自动进入严格合格计数。
- 作者权重原生验证与我方从头训练结果分开；历史目标和已评估保护RX不当作新盲测。

## 登记队列

`evidence/REGISTRATION_v2.json`登记42个fit：Shen原生Triplet-CIS在TIFS22上3个种子；WiSigCNN在两个子集上各4折×3种子；TIFS23官方FCN在TIFS22上3个、Federated双向6个、TMC两折6个。原生训练轮数上限和patience保留，允许明确披露的源数据协议适配。

`evidence/MA_REPAIR_REGISTRATION.json`另登记3个TIFS22源训练修复。保留论文VII-A从头训练的CE+NT-Xent机制，改为监控完整增强验证目标，固定Adam0.0003、batch32、plateau10、early-stop30。当前G1仍有作者仿真器不可获得的限制，G2待完成，不能提前计数。

`evidence/CAI_REGISTRATION.json`登记1个均衡输入原生6:6重建和24个固定w0适配fit，每个fit含教师和学生各100轮。全文2398页规定两等长分支，教师输出256维，因此学生修复为512维；保留相位教师蒸馏和跨源RX均值/协方差对齐。原生源诊断失败则保留全部证据并暂停该方法适配，不影响其他方法。RX与抽包精确映射未公开，原生重建与发表结果的差值只作诊断；原生均衡结果永不混入w0主表。

失败cohort不阻塞其他独立cohort。所有种子保留，不混用新旧配方组成均值；任何新一轮源域调整必须另行登记，不根据目标分数改变配置。

## 当前证据

- `evidence/ENGINEERING.json`：三个官方网络与TensorFlow逐输出对照，官方SciPy前端对照，RMSprop/Adam多步算术对照。
- `results/NATIVE_REPRODUCTION.csv`：Shen作者Extractor1、每类100包注册/100包测试、KNN15的十场景结果。它是G2替代证据，不是我方新训练成绩。
- `evidence/FROZEN_REUSE_VERIFICATION.json`：78个冻结fit及74个既有保护结果文件的哈希核验。
- `results/IBRFF_NATIVE_WEIGHT_VALIDATION.csv`：两个官方第二阶段权重在许可源RX上的验证；旧移植与官方骨干输出一致，nHSIC数值和梯度另有核验。
- `evidence/CAI_IMPLEMENTATION_CHECK.json`：全文哈希、特征维度推导、修复后的官方网络逐输出一致性、FFT相位及独立CORAL值/梯度检查；`CAI_NATIVE_DATA.json`封存原生源接收机和抽包ID。
- `IMPLEMENTATION_DIFF.md`：逐方法差异、适配和当前限制。
- `results/SOURCE_TRAINING_QUALIFICATION.csv`、`FAMILY_COVERAGE.csv`、`FINAL_EXTERNAL_RESULTS.csv`及`EXTERNAL_COMPLETION_CHECK.json`：逐源fit、独立家族覆盖、完整指标与验收。
- `results/MODEL_COST_ACCOUNTING.csv`：实际前向Conv/Linear MAC与参数量，不包含FFT、KNN和其他非MAC运算；空闲GPU的完整推理时间另存`INFERENCE_COSTS.csv`，不把并发训练时的时间作为推理结果。

## 本地执行与恢复

工作目录：`D:\crossatten\worktrees\tifs-hstem-submission`。Python：`D:\crossatten\.venv\Scripts\python.exe`。执行文件与权重：`D:\crossatten\.execution-s65plus`。

```powershell
& D:\crossatten\.venv\Scripts\python.exe research\s65_external_audit\run_queue.py
& D:\crossatten\.venv\Scripts\python.exe research\s65_external_audit\ma_repair.py
& D:\crossatten\.venv\Scripts\python.exe research\s65_external_audit\run_cai.py
& D:\crossatten\.venv\Scripts\python.exe research\s65_external_audit\finish_run.py --watch
```

训练逐epoch保存模型、优化器和随机状态；已完成且SHA一致的fit直接复用。`run_queue.py`有独占锁。执行Ma恢复前，应先确认该Ma进程已经停止，避免重复启动同一cohort。

`STATUS.json`、`MA_STATUS.json`、`CAI_STATUS.json`及`REPORTING_STATUS.json`位于执行目录。主训练日志为`stdout_v2.log`/`stderr_v2.log`，Ma日志为`ma_stdout.log`/`ma_stderr.log`，Cai日志为`cai_stdout.log`/`cai_stderr.log`。

训练worker退出后，报告worker完成固定目标评价、冻结核验、推理计时、结果导出及包含权重/预测/失败记录的ZIP64归档。归档不包含原始IQ和中间优化器恢复状态。随后只提交本任务目录并推送`exp/s65-final-experiment-acceptance`，通过现有非交互GitHub授权上传实验归档；分支改变、存在无关暂存文件或上传失败时，保留本地归档并明确记为Pending，绝不强制推送或索要/保存token。

## 尚未完成

Ma三个种子的源验证准确率为75.75%、10.00%、99.75%，完整cohort仍未通过；十场景均值为49.683%，全部种子都保留。TIFS23 FCN亦有源塌缩，不能作为成功复现计数。历史IB-RFF/ASKNet/WaveMLP的完整cohort审计、Federated失败方向的原因、Cai原生训练与固定未均衡适配，以及新增独立家族仍须完成。当前队列本身不足以保证每条目五个合格家族。以`EXTERNAL_COMPLETION_CHECK.json`为准，不能把执行完一轮当作最终科研验收通过。

网络结构、算子及研究思路分别来自注册表内的作者工作；参考源代码和权重的许可由各官方仓库定义。原始数据不随本轮代码/权重归档发布。
