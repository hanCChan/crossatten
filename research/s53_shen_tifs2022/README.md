# S53 Shen TIFS 2022

当前正式对照为**八方法、三种子、24阶段**，ASKNet已按作者指示排除。详见 [协议](S53_PROTOCOL.zh-CN.md)、[状态说明](S53_STATUS.zh-CN.md) 和 `evidence/S53_SCOPE_AMENDMENT.json`。

**训练与统一评价已经完成。** 完整数字、失败种子、复核、CFO诊断、B1/B128实测与科研解释见 [结果报告](S53_RESULTS.zh-CN.md) 及 [诊断报告](S53_DIAGNOSTICS.zh-CN.md)。`report_results.py --package` 输出包含24组权重和240份预测的结果包；原始数据按官方URL和SHA-256获取。

在既有仓库和Python环境中，当前协调入口为：

```powershell
python research/s53_shen_tifs2022/autorun_active.py
```

需要分别运行时：

```powershell
python research/s53_shen_tifs2022/active_protocol.py
python research/s53_shen_tifs2022/evaluate_active.py
```

原始 `execution.py`、`evaluate.py`、`autorun.py` 与27阶段登记保留为历史溯源；当前不直接使用原始27阶段入口。现有训练与断点沿用原始数据／任务绑定，当前范围修订另行绑定训练和评价封存，避免重写已完成结果。

数据已从 `D:/crossatten/LoRa_RFFI.zip` 验证提取。模型、代码、增强、源验证选模和包清单保持冻结。全部24阶段封存后才读取目标数据进行识别评价。

实际执行依赖该研究仓库和原始数据；先前准备包不是当前科研结果包。历史下载恢复脚本与合成入口检查继续保留；不将合成检查作为正式实验。
