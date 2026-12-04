# S55 WiSig HStem

72/72次正式训练及CR/CRD评价已完成，状态见 `evidence/S55_EXECUTION_STATUS.json`，训练登记为 `evidence/S55_REGISTRATION.json`。

HStem的RX等权CRD准确率为ManyRx 90.277%、ManySig 94.794%；相对等计算FR分别为+0.393pp与−0.097pp，两个配对条件区间均跨零。完整结果见 [S55_RESULTS.zh-CN.md](S55_RESULTS.zh-CN.md)，逐种子、逐折、外部参考、困难RX与交错计时复核见 [完成核查与科研解读](audit/S55_RESULT_REVIEW.zh-CN.md)。

两数据集×四折×三种子×三模型，各40完整epoch，总455,400次优化更新。W0复用历史ERM+EMA0.999/源fit-only BN校准；不做目标选模、不使用LoRa增强、不移植有角色暴露的旧预训练权重。

```powershell
python research/s55_wisig_hstem/autorun_s55.py
```

上述为本轮已执行的入口。协调器依次执行训练、全部权重封存后的CR/CRD评价、预测校验、效率测量、中文报告及结果ZIP。训练时每完整epoch保存学生、EMA、优化器、调度器与随机数状态。当前实验已经完成；查阅报告和封存预测即可，无需重启入口。

初始结果包为 `D:/crossatten/outputs/S55_RESULTS.zip`，完整核查版本为 `D:/crossatten/outputs/S55_RESULTS_REVIEWED.zip`。两者保留同一套72组权重及144份原始预测，核查版另包含源域/逐种子/逐折统计、完整状态和5组交错计时；均附SHA-256清单。原始IQ不在结果包内，复现需仓库对应代码与登记的原始数据。

协议文件为 `S55_PROTOCOL.zh-CN.md`，原型/source选择记录与工程检查均在 `evidence/`。S54原始数据由作者准备，不阻塞当前WiSig任务。现有TIFS主稿不修改。
