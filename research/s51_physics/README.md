# S51 物理扰动诊断与源域筛选

[实验报告](results/S51_AB_RESULTS.zh-CN.md) · [源域登记](results/S51_B_REGISTRATION.json) · [日期与包清单](results/S51_SOURCE_FOLDS.csv)

## 复现

使用 S50 所用的 Python 环境、原始 IQ、S50 冻结数据目录和 12 组封存权重。从仓库根运行下列命令。数据根目录在 `cohort.py` 的 `BASE`、`RAW` 和 `OUT`。复现者可在相同目录结构下重放以保持字节级登记摘要。发布包中有全部 S50 输入权重与 S51-B 选中的逐策略、逐折权重。原始采集与裁剪索引见 [S50 的数据协议](../s50_osu_ma/S50_PROTOCOL.zh-CN.md)。

```powershell
python research/s51_physics/check_physics.py
python research/s51_physics/screen.py
python research/s51_physics/diagnose.py
python research/s51_physics/verify_results.py
python research/s51_physics/measure.py
python research/s51_physics/report.py
```

`screen.py` 只读取 4,400 个室内源包，使用第 1、4 个日期与第 2、3、5 个日期组成互补验证折。每个折以相同随机初始化比较四种策略，在每轮结束时保存可恢复状态。已有完整任务会先检查封存摘要。固定验证噪声和压力条件独立于训练抽样。

`diagnose.py` 使用原始 S50 权重、400 个原源验证包和 1,200 个已揭晓位置包。源训练包仅用于建立类中心及频谱描述。结果表格逐干预、逐模型、逐拟合种子保留准确率、margin、特征距离与错误翻转。归档的逐包文件中，`packet_index` 为 S50 相应角色清单的零起始行号，`tx` 和 `prediction` 均为一起始设备编号。阶段 B 的决策不读取这批诊断预测。

在程序结束且 GPU 空闲时运行计时。压缩包内的 `SHA256.json` 给出每个成员文件的 SHA-256；压缩包自身的摘要保存在旁边的 `.zip.sha256`。训练中的恢复文件保留在本地，复现实验使用封存的最佳权重、训练历史和配置。源包划分、当前方法选择与已揭晓位置评价的口径在报告中分别标注。

