# HStem 第三轮补充材料

基线为 80dafc4。S48-A 已完成真实源验证推断，S45-C 已完成 RX2 源段和当前可查的采集事件核验。S46-C 正式入口已通过实际训练循环的合成恢复测试，正式启动待作者明确授权。S47 当前严格隔离门槛未通过。

| 文件 | 内容 |
|---|---|
| S48A_REPORT.zh-CN.md | 真实冻结模型机制结果与解释 |
| S48A_FROZEN.json | 12 检查点摘要、500 源包 ID、采样率、指标和代码 |
| S48A_FEATURES / DECOMPOSITION / DECISIONS.csv | 全部层、符号、强度和六组实验 |
| packet_margins/ | 本地交付包中的六组逐包 margin、翻转标志和尺度 |
| S45C_PROTOCOL.zh-CN.md | RX2 物理检查、事件结论、共同带宽与模型适配 |
| S45C_CANDIDATE_PACKETS.csv | 从历史检测冻结清单复算的 3,224 个候选 crop |
| S46C_PROTOCOL.json | 待作者授权的六次确定配置 |
| S46C_SMOKE.json / S46C_SMOKE_LOG.json | 含批游标、学习率、选模和全部随机流的完整恢复 |
| S46C_SMOKE_ATTEMPT_1.json | 初次 CUDA CE 合成夹具类型错误 |

在完整对应 Git 工作树和本地缓存环境中，可用已有 .venv Python 重做 S48-A 与 S45-C。它们分别绑定当前冻结登记和读取日志。重复真实源读取应使用独立审计目录保留原日志。正式训练器为 s46c.py，目标评价和费用测量为 s46c_report.py。需要与草案摘要绑定的作者授权记录和完成全部六次的检查点封存。原论文、图表、S26 历史结果及前两轮审计随对应 Git 版本保留。
