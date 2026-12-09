# S65+ 最终外部基线原生复现审计与补全

只处理外部基线；HStem、A2、FR、既有权重、数据划分和保护RX结果冻结。只使用本地RTX4060，不连接A100。

## 事实与验收

- 五条目：TMC、TIFS22、Federated、ManyRx、ManySig。项目仍为五个原始数据集；最终主表的五条目来自其中四个原始数据集。
- 每条目至少五个独立且适用的论文家族。FAN/IB-RFF、Shen CE/DANN以及Ma变体分别合并。内部消融不计入。
- 按最新用户要求采用G1适用性、G2核心实现、G3源训练充分性、G4统一公平评价、G5结果可复现性。原生重建/发表分数仅作辅助参考，不要求达到发表准确率；80%验证/90%训练标志仅为诊断，不是普适资格门槛。新口径封存在`evidence/UNIFIED_PROTOCOL_ACCEPTANCE_v3.json`。
- 历史家族数3/2/3/3/3保留为旧记录；可信历史预测、配置、日志、固定划分及指标复算经核验后可以复用。权重缺失单独披露，不因此自动判FAIL或强制重训。
- 作者权重原生验证与我方从头训练结果分开；历史目标和已评估保护RX不当作新盲测。

## 登记队列

`evidence/REGISTRATION_v2.json`登记42个fit：Shen原生Triplet-CIS在TIFS22上3个种子；WiSigCNN在两个子集上各4折×3种子；TIFS23官方FCN在TIFS22上3个、Federated双向6个、TMC两折6个。原生训练轮数上限和patience保留，允许明确披露的源数据协议适配。

`evidence/MA_REPAIR_REGISTRATION.json`另登记3个TIFS22源训练修复。保留论文VII-A从头训练的CE+NT-Xent机制，监控完整增强验证目标，固定Adam0.0003、batch32、plateau10、early-stop30。有限抽头/Jakes近似明确披露；按新口径核心实现可通过披露适配验收，完整cohort仍因一个源失败种子不计入合格家族。不再扩大Ma学习率搜索。

`evidence/CAI_REGISTRATION.json`登记1个均衡输入原生6:6重建和24个固定w0适配fit，每个fit含教师和学生各100轮。全文2398页规定两等长分支，教师输出256维，因此学生修复为512维；保留相位教师蒸馏和跨源RX均值/协方差对齐。RX与抽包精确映射未公开，原生重建与发表结果的差值只作诊断，不阻塞24次统一协议训练；原生均衡结果永不混入w0主表。

此前登记的48个WiSig权重恢复fit已按最新要求停止：完成5个ASKNet源fit和一个未完成检查点，均保留；不拼接替换历史完整cohort。`WIFI_WEIGHT_RESTORATION_SCOPE_CORRECTION.json`记录纠正。历史WaveMLP J5/K32作为明确披露的统一协议适配保留，不仅因为与发表配置J4/K16不同就强制重训。

`evidence/LORA_SUPPLEMENT_REGISTRATION.json`只为实际家族缺口登记33个fit：Triplet用于TMC/Federated各6个，ASKNet论文候选配置用于TMC6/TIFS22三/Federated6个，WaveMLP完整8192点适配及Federated作者集中式对比学习用于TIFS22各3个。Cai退出后再顺序使用本地GPU。保留官方核心、固定预算和全部种子；新配方不与旧高分种子拼接。ASKNet保留完整4095模式QR酉算子，只作数学等价的乘法结合与参数不变时的验证缓存；数值及梯度检查见`LORA_SUPPLEMENT_IMPLEMENTATION_CHECK.json`。

失败cohort不阻塞其他独立cohort。所有种子保留，不混用新旧配方组成均值；任何新一轮源域调整必须另行登记，不根据目标分数改变配置。

## 当前证据

- `evidence/ENGINEERING.json`：三个官方网络与TensorFlow逐输出对照，官方SciPy前端对照，RMSprop/Adam多步算术对照。
- `results/NATIVE_REPRODUCTION.csv`：Shen作者Extractor1、每类100包注册/100包测试、KNN15的十场景结果。它是G2替代证据，不是我方新训练成绩。
- `evidence/FROZEN_REUSE_VERIFICATION.json`：78个冻结fit及74个既有保护结果文件的哈希核验。
- `results/IBRFF_NATIVE_WEIGHT_VALIDATION.csv`：两个官方第二阶段权重在许可源RX上的验证；旧移植与官方骨干输出一致，nHSIC数值和梯度另有核验。
- `evidence/CAI_IMPLEMENTATION_CHECK.json`：全文哈希、特征维度推导、修复后的官方网络逐输出一致性、FFT相位及独立CORAL值/梯度检查；`CAI_NATIVE_DATA.json`封存原生源接收机和抽包ID。
- `evidence/WIFI_OFFICIAL_IMPLEMENTATION_CHECK.json`：两篇全文哈希、ASKNet独立NumPy频谱/酉算子核验、WaveMLP独立复数卷积/转置卷积检查、核心梯度与实际参数量；`WAVEMLP_AUTHOR_SOURCE_VALIDATION.csv`为作者权重在许可源RX上的独立验证。
- `IMPLEMENTATION_DIFF.md`：逐方法差异、适配和当前限制。
- `results/SOURCE_TRAINING_QUALIFICATION.csv`、`FAMILY_COVERAGE.csv`、`FINAL_EXTERNAL_RESULTS.csv`及`EXTERNAL_COMPLETION_CHECK.json`：逐源fit、独立家族覆盖、完整指标与验收。
- `FINAL_EXTERNAL_RESULTS_DETAILED.zh-CN.md`：逐条目/方法的 Accuracy、Macro-F1、跨种子标准差、最差RX及G1–G5详表，并解释当前家族缺口。
- `results/MODEL_COST_ACCOUNTING.csv`：实际前向Conv/Linear MAC与参数量，不包含FFT、KNN和其他非MAC运算；空闲GPU的完整推理时间另存`INFERENCE_COSTS.csv`，不把并发训练时的时间作为推理结果。
- `results/HISTORICAL_WIFI_ARTIFACT_AUDIT.csv`：96个历史WiSig fit的曲线、预测和本地权重位置核验；`HISTORICAL_WIFI_RECOMPUTED_METRICS.csv`从已有分数重算统一类别Macro-F1和混淆矩阵，不打开目标IQ。当前记录路径和本地对应目录未找到这96个历史权重，不能把历史分数当作完整权重归档。
- `results/HISTORICAL_WIFI_ACCEPTANCE_v3.csv`及`evidence/HISTORICAL_WIFI_REUSE_REVIEW_v3.json`：96个完整历史fit均通过固定划分、公平支持和原有Git记录溯源；24个CSV只存在CRLF/LF差异，原始预测未改变。按新口径复用并披露权重缺失，不宣称重做目标推理。
- `results/HISTORICAL_LORA_ACCEPTANCE_v3.csv`及`evidence/HISTORICAL_LORA_REUSE_REVIEW_v3.json`：75个历史源fit和354个目标RX/场景fit单元完成封存核验与指标复算；可获得的原始权重保留。Federated目标10%与源训练坍塌分开判断；TIFS22十场景来自同一物理RX，不伪称十个RX。
- `results/FCN_SOURCE_LR_PROBE.csv`：3个种子×2个学习率×5轮源域短诊断，六次源验证均10%；保留全部权重与预测，但不计为完整或合格基线。
- `results/FINAL_ACCEPTANCE_CHECKLIST.csv`：12项当前验收快照，逐项标明PASS/FAIL/PENDING和证据；并非最终通过声明。

## 本地执行与恢复

工作目录：`D:\crossatten\worktrees\tifs-hstem-submission`。Python：`D:\crossatten\.venv\Scripts\python.exe`。执行文件与权重：`D:\crossatten\.execution-s65plus`。

```powershell
& D:\crossatten\.venv\Scripts\python.exe research\s65_external_audit\run_queue.py
& D:\crossatten\.venv\Scripts\python.exe research\s65_external_audit\ma_repair.py
& D:\crossatten\.venv\Scripts\python.exe research\s65_external_audit\run_cai.py
& D:\crossatten\.venv\Scripts\python.exe research\s65_external_audit\resume_lora_supplement.py --watch-cai
& D:\crossatten\.venv\Scripts\python.exe research\s65_external_audit\finish_run.py --watch
```

训练逐epoch保存模型、优化器和随机状态；已完成且SHA一致的fit直接复用。`run_queue.py`有独占锁。已取消的`run_wifi_repair.py`不作为默认后续任务。Cai曾发生一次CUDA非法访存，旧日志和失败记录完整保留，并按原配置从最后完整检查点恢复，详见`evidence/CAI_CUDA_RECOVERY_1.json`。

2026-12-08晚间续跑入口使用`resume_lora_supplement.py`：它保留已登记科学代码与训练配置，只将补充队列评价器的登记文件指向`LORA_SUPPLEMENT_REGISTRATION.json`，避免误用42-fit主队列的哈希。修正有正反例测试，证据见`LORA_EVALUATION_BINDING_REPAIR.json`。第一个TMC Triplet任务从完整第62轮检查点恢复，原中断日志和随机状态均保留。

按用户要求，另用独立的`keep_awake_until_done.py --pid <训练实际PID> --pid <收尾实际PID>`守护两项进程。它设置Windows SystemRequired、ExecutionRequired请求并每15秒刷新线程唤醒状态；插电及电池供电均生效，屏幕可正常熄灭，不修改电源方案。两项进程全部退出后自动释放，状态见执行目录`SLEEP_GUARD_STATUS.json`。实际PID通过进程句柄跟踪，避免PID被复用后错误延续。守护可以用`--probe`核验API；若重启训练或收尾进程，应为新PID重新启动守护。

`STATUS.json`、`MA_STATUS.json`、`CAI_STATUS.json`、`WIFI_STATUS.json`及`REPORTING_STATUS.json`位于执行目录。主训练日志为`stdout_v2.log`/`stderr_v2.log`，Ma日志为`ma_stdout.log`/`ma_stderr.log`，Cai日志为`cai_stdout.log`/`cai_stderr.log`，原生WiSig恢复日志为`wifi_repair_stdout.log`/`wifi_repair_stderr.log`。

训练worker退出后，报告worker完成固定目标评价、冻结核验、推理计时、结果导出及包含权重/预测/失败记录的ZIP64归档。归档不包含原始IQ和中间优化器恢复状态。随后只提交本任务目录并推送`exp/s65-final-experiment-acceptance`，通过现有非交互GitHub授权上传实验归档；分支改变、存在无关暂存文件或上传失败时，保留本地归档并明确记为Pending，绝不强制推送或索要/保存token。

## 尚未完成

本轮Ma原生验证队列三个种子的源验证准确率为75.75%、10.00%、99.75%，该完整cohort未通过；十场景均值49.683%，全部种子保留。S61独立完整修复的76.838%另行复核与计数，旧S53不混入该结果。TIFS23 FCN亦有源塌缩，不能作为成功复现计数；有限6次短诊断已结束，不继续盲目扩大网格。Cai固定w0的24个fit完成后，当前合格家族为TMC3/TIFS22三/Federated3/ManyRx5/ManySig5。33个LoRa缺口fit继续执行。登记不等于保证通过，以持续更新的`EXTERNAL_COMPLETION_CHECK.json`为准。

网络结构、算子及研究思路分别来自注册表内的作者工作；参考源代码和权重的许可由各官方仓库定义。原始数据不随本轮代码/权重归档发布。
