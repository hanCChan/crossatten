# HStem 第二轮：在既有贡献上增加互补证据

基线为680df62，日期2026-12-01。本轮完成 S45-B 物理诊断、S46-B 单一候选工程审计、S47 草案修订和 S48 机制研究设计。正式训练0次；论文、原实验、原图、旧候选设计与第一轮审计保持不变。

优先阅读 CONTRIBUTION_EVIDENCE_PLAN.zh-CN.md。它将已成立的性能/参数效率/判别特征贡献与后续预算、物理机制和独立采集系统验证连起来，不是新的论文措辞或防御性声明。

## 本轮交付

| 目录/文件 | 实际完成内容 |
|---|---|
| research/s45b_physics_protocol | 630个CFO/Timing/SNR真值用例、30个分数定时用例、75个RX1源窗口、访问日志、BW/SF与TrueIB检查、事件/时间块审计 |
| research/s46b_compute_matched_fr | 唯一FR候选、6组参数/MAC/梯度/秩/初始化检查、磁盘完整恢复及另一次新Python进程CUDA恢复、源域权限测试、修订6次登记草案 |
| research/s47_independent_lora/*ROUND2* 与 *s46b-amendment* | 以FR替换辅助Patch-Lite的4模型×2方向×3种子草案；原草案仍保留 |
| research/s48_feature_stability | 物理扰动、共同内容时移、防塌缩指标及合成测试；真实模型机制实验未执行 |
| research/hstem_evidence_round2/figures | 两张独立审计图的PDF/SVG/PNG、数据来源、图注与替代文本，不替换论文图片 |

## 复现命令

在完整 crossatten 对应 Git 工作树中运行，推荐已有 `D:/crossatten/.venv/Scripts/python.exe`（Torch2.5.0+cu124）。这些脚本不提供正式训练入口。

```
python research/s45b_physics_protocol/synthetic_gate.py
python research/s45b_physics_protocol/fractional_gate.py
python research/s46b_compute_matched_fr/engineering_gate.py
python research/s46b_compute_matched_fr/process_resume_gate.py
python research/s46b_compute_matched_fr/compatibility_25.py
python research/s48_feature_stability/synthetic_tests.py
python research/hstem_evidence_round2/compile_reports.py
python research/hstem_evidence_round2/plot_audits.py
python research/hstem_evidence_round2/validate_and_package.py
```

前两项仅NumPy信号测试；模型工程检查使用合成张量和合成标签，optimizer更新属于恢复验证，不是科研fit。GPU恢复完整核验需要可用CUDA环境；CPU回退不得被报告成CUDA通过。真实源域复核另用 `source_audit.py --run-id 新的唯一标识`，会只读访问已登记RX1 0–10秒的75个完整上下文并追加新的独立日志，不能覆盖旧访问记录。它不读取RX2波形、HDF或分类器。

该ZIP保存本轮源码/配置/报告及必要依赖源码，不含原始IQ、真实/合成checkpoint、token或私有审稿信。完整初始权重比对仍引用既有本地历史pairing.json；若别的机器没有旧档案，应报告该子项不可验证，不伪造通过。

## 建议

S46-B：GO进入唯一候选与6次登记的作者冻结审阅。S45-B/S47：MODIFY数据/事件协议后再冻结24次。S48：指标代码与设计可用于下一阶段源域分析。所有草案都未获本轮正式训练授权。

真实贡献由已有结果和新增可验证证据共同建立。CM-LP-FR尚无准确率；新CFO诊断未进入分类流程；S48尚无真实模型结论。每项测试的通过、拒绝及未验证条件分别保留，不以新增实验否定原结果，也不提前承诺普适性。

软件与流程来源（包括 scientific-visualization 技能的当前文献引用）见 SOFTWARE_AND_SOURCES.md，仅在研究软件说明中致谢，不修改论文参考文献。
