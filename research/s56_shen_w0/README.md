# S56 Shen-W0

根据作者2026-12-05指令，恢复原始Shen四阶段HStem＋PlainMHA，进行两个原Source/Dev折、201/202/203种子的六次W0训练。保留历史A六组结果，统一数值口径独立复评；不迁移WiSig短输入或结构。

配方、训练预算差异与权限范围见S56_PROTOCOL.zh-CN.md。状态见evidence/S56_EXECUTION_STATUS.json，数据与训练登记在evidence/。执行入口为：

```powershell
python research/s56_shen_w0/autorun_s56.py
```

入口依次训练、封存、统一A/B Dev评价、逐包核验及打包。训练阶段支持完整epoch恢复。已有评价封存后不重启入口，以保留预测。结果位于S56_RESULTS.zh-CN.md与D:/crossatten/outputs/S56_RESULTS.zip；原始IQ不随结果包分发。
