# S52 鲁棒性与设备判别性平衡研究

[完整报告](results/S52_REPORT.zh-CN.md) · [训练前登记](results/S52_REGISTRATION.json) · [源域决定](results/S52_DECISION.json)

新增 OSU A2 去 CFO 补充机制实验：[固定六次训练登记](results/OSU_CFO_ABLATION_REGISTRATION.json) · [执行状态](results/OSU_CFO_ABLATION_EXECUTION_STATUS.json)。仅比较 HStem / FR 的 A2-no-CFO 三种子结果，不替换冻结跨数据集主表；完整训练与一次目标评价封存后，由 `report_cfo_ablation.py` 独立重算指标，再归档并推送 GitHub。

本轮复用 S51 的冻结数据、两个日期隔离折和 A2/A3 源域结果，只新增 A4 的两次 80 轮筛选。预注册规则使用每折干净、压力准确率以及最差记录和文件准确率第 10 百分位。回退 A2 时复用原 S51-C 九组同种子权重，新增完整训练数为零。A3/A4 入选分支统一执行三个 Tokenizer、三个种子、200 轮的完整训练。

使用 S50/S51 相同环境，从仓库根执行下列入口。数据与封存权重依赖原项目路径，代码中的 BASE、PREVIOUS 与 OUT 给出目录。

```powershell
python research/s52_balance/screen_select.py
python research/s52_balance/diagnose_stages.py
python research/s52_balance/run_final.py
python research/s52_balance/evaluate_selected.py
python research/s52_balance/verify_selected.py
python research/s52_balance/report_package.py
```

复现需要完整仓库及其原始冻结 IQ 缓存。结果包保存两次 A4 权重、四组复用的源域 A2/A3 权重、S50 与 S51-C 的原权重、训练历史、配置、原始日志、逐包预测和 CFO 决策、全部几何与 margin 统计。包内 SHA256.json 给出每个成员的摘要，压缩包旁边的 .zip.sha256 校验整体文件。归档包为 D:/crossatten/outputs/S52_BALANCE_RESULTS.zip。
