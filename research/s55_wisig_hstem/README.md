# S55 WiSig HStem

作者已授权按附件开展跨波形验证，WiSig优先。当前数据、结构与实际训练入口已通过检查，72阶段正式登记为 `evidence/S55_REGISTRATION.json`。当前进度见 `evidence/S55_EXECUTION_STATUS.json`。

两数据集×四折×三种子×三模型，各40完整epoch，总455,400次优化更新。W0复用历史ERM+EMA0.999/源fit-only BN校准；不做目标选模、不使用LoRa增强、不移植有角色暴露的旧预训练权重。

```powershell
python research/s55_wisig_hstem/autorun_s55.py
```

协调器依次执行训练、全部权重封存后的CR/CRD评价、预测校验、效率测量、中文报告及结果ZIP。每完整epoch保存学生、EMA、优化器、调度器与随机数状态；重启相同入口将核验并复用已完成结果及断点。

协议文件为 `S55_PROTOCOL.zh-CN.md`，原型/source选择记录与工程检查均在 `evidence/`。S54原始数据由作者准备，不阻塞当前WiSig任务。现有TIFS主稿不修改。
