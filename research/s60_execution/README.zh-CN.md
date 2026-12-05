# S60 执行与覆盖核查

依据作者本轮粘贴的S60方案执行，不修改S58、S59、论文或其共享代码。五个评测条目的覆盖清单见EXTERNAL_COVERAGE.zh-CN.md及CSV/JSON；WiSig两子集不是独立数据来源，FR/Long-Patch不计为外部方法。

正式新增矩阵为：S60-A 18个阶段（12次从头初始化，IB继承对应FAN）、S60-B 18次深度拟合、S60-C 18次联合消融拟合，共54个新增阶段。B/C复用相同六组S58四阶段A2参考；其复用不重复计数。C的A历史训练允许TF32，因此为统一精度重跑A-HStem和A-FR；原有数值保留。

只有一块RTX4060 Laptop，正式任务串行排队。源域诊断不计作正式训练；其候选、失败与全部更新完整保留。A的源收敛门槛不通过时保留SOURCE_REVIEW_REQUIRED，队列继续B/C；不会自动打开目标“看看效果”。

入口（在仓库根目录，使用已有D:/crossatten/.venv/Scripts/python.exe）：

```powershell
python research/s60_execution/test_protocols.py
python research/s60_depth/study.py check
python research/s60_depth/study.py register
python -u research/s60_execution/run.py
```

run.py使用操作系统文件锁，支持中断后从完整epoch的模型、优化器、RNG和最佳权重恢复；阶段失败会写明错误并继续其余独立阶段，不伪装完成。执行状态D:/crossatten/.execution-s60/STATUS.json，逐轮日志在.execution-s60a或.execution-s60bc/runs；B/C另有LIVE.json。每个子研究全部新权重封存后才评价自己的目标；S58历史封存不能解锁新研究目标。Confirm与六台受保护Shen RX始终拒绝访问。

各阶段自动输出源收敛和训练成本、逐包logits、逐TX/RX、Accuracy/Macro-F1、混淆矩阵、配对效应、B1/B128延迟/吞吐/显存及有边界说明的MAC。B输出源域逐层最近类中心诊断、算术/梯度RF和预定开发选择；C输出结构、策略和交互项。训练曲线以完整逐轮CSV交付。

每个阶段完成后自动归档ZIP和SHA到D:/crossatten/outputs，包含选中权重与结果，逐轮大优化器断点保留在本地执行目录。代码、协议与全部科学结果（含失败）通过限定三个S60目录的git提交推送writing/tifs-hstem-submission；不加入其他未跟踪的论文美术文件。

S61还未执行。必须先完成S60并冻结最终结构及配方，才能安排受保护RX的独立确认。本队列不将开发选择写为普遍最优，也不把双视图A2描述为与A等训练计算。
