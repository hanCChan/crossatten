# 消融和机制证据

## 冻结配方下的 TMC 证据

| 阶段 | 配置 | Accuracy % | 种子 SD pp | 最差RX % |
|---|---|---:|---:|---:|
| S60-B | ('H2', 'A2') | 98.085 | 0.264 | 93.233 |
| S60-B | ('H3', 'A2') | 98.450 | 0.145 | 94.467 |
| S60-B | ('H4', 'A2') | 98.628 | 0.090 | 96.050 |
| S60-B | ('H5', 'A2') | 98.457 | 0.206 | 94.417 |
| S60-C | ('FR', 'A') | 95.292 | 0.533 | 91.817 |
| S60-C | ('FR', 'A2') | 97.888 | 0.281 | 92.017 |
| S60-C | ('H4', 'A') | 97.178 | 0.133 | 93.517 |
| S60-C | ('H4', 'A2') | 98.628 | 0.090 | 96.050 |
| S61-D | ('no_CFO', 'no_CFO') | 98.707 | 0.137 | 96.017 |
| S61-D | ('no_channel', 'no_channel') | 98.045 | 0.232 | 93.500 |
| S61-D | ('no_phase', 'no_phase') | 98.573 | 0.183 | 95.417 |
| S61-D | ('two_view_AWGN', 'two_view_AWGN') | 96.688 | 0.266 | 93.233 |

深度研究为精确/近似预算匹配下的深度与分配比较；二阶段还含分组投影，宽度/卷积核也不同。它不是其他因素完全不变的纯深度实验，也不证明四层全局最优。来源 `sources/research/s60_depth/S60B_RESULTS.zh-CN.md` 和 `data/FINAL_ABLATIONS.csv`。

HStem 的 A→A2 收益1.450 pp，FR为2.597 pp，结构差距从1.887降至0.740 pp，交互差为−1.147 pp；不能宣称超加性协同。A2下最差RX HStem96.050、FR92.017，差4.033 pp。单因素 no-CFO 的平均准确率98.707略高于完整A2的98.628，但完整A2按登记的鲁棒性、SD等综合规则保留。

## 历史机制资产

`data/HISTORICAL_STRUCTURE.json` 保留 HStem/Patch-Lite/Long-Patch、历史同支持/参数匹配结果及原条件置信区间；`data/HISTORICAL_KERNEL_CONTROLS.json` 与 `data/HISTORICAL_BN_GELU_RESULTS.csv` 保留S22局部支持、BN相关臂与contrast；`data/HISTORICAL_FACTORIAL.json` 保留历史S28配置。每份文件自带原commit/路径/sha256。旧H0约97.335%的曲线、混淆矩阵、bootstrap和PCA仅对应旧权重，不得替换成98.628%的标题后继续使用。

历史臂含义：H0为完整HStem，P0为Patch-Lite，H1为插值展开的Overlap-Patch，H2去掉tokenizer三个BN；S1为256→340→256的满秩平滑参数化，S2将BN替换为仅保留通道仿射。H0−S2不能分离批统计、运行统计和优化动力学。H3（NoGELU）在S21登记为条件候选，但summary的H3_executed=false、README说明执行器不允许运行；S22也明确停止、不追加H3。未找到与冻结最终配方等价的已完成独立GELU消融数值，因此不把附件的“BN/GELU均已完成”概括照录，也不补跑。

正文的机制论证应优先引用最新同输入/后端、等tokenizer算术的FR对照；历史BN、局部支持和表征证据以补充材料独立小节给出，并按原条件解释。GELU仅有上述理论分析及未执行登记，不列为已完成消融。

## OSU：诊断与已完成干预

S51/S52曾观察到TX1/TX3与TX6/TX7的频偏分布重叠增大，属于诊断性关联证据。最新6次A2-no-CFO干预是独立的开发阶段补充实验，观察过OSU目标结果后登记：两个结构×三个固定种子，200轮，其他A2组件保持。

HStem去CFO：办公室82.750→99.000%，室外96.333→64.583%，室内100→90%，总体93.028→84.528%。TX1召回1.667→100%，TX7为26.667→100%。FR总体93.806→82.472%，办公室85.167→94.500%。这支持当前协议下的判别性/扰动鲁棒性权衡；不证明CFO是唯一原因，也不支持继续按目标分数搜索CFO范围。

所有细节、种子SD和设备结果见 `sources/research/s52_balance/results/OSU_CFO_ABLATION_REPORT.zh-CN.md`、对应CSV及封存。主表继续使用原完整A2，不以事后最高分替换。

## 另外两项历史OSU负结果

`sources/research/s65_external_audit/results/OSU_SCOPE_AUDIT.csv` 的前两条历史记录保留：S49的22TX Outdoor_DiffTx为24/24 fit，HStem Accuracy27.40%、Macro-F1为22.43%，Shen-CE为33.17%/29.71%，低5.77pp；RX2 TX11仅4包并保留低覆盖标记。S50原AWGN配方为12/12 fit，HStem84.19%/79.01%，Ma89.94%/88.31%。这两个旧配方/类别协议不与冻结主表的十类OSU A2结果混合。S49的25类草案仍是未授权0/24。

该范围CSV末行仍写着“Current_final_main_table_OSU_coverage=GAP/no final A2”，属于过时快照，与已封存S51-C和最终OSU八方法比较矛盾；本包保留原文件，但当前结论以OSU_FINAL_COMPARISON_SEAL及最终结果CSV为准，不能继续引用该末行为“OSU未做A2”的证据。冲突摘要见data/EVIDENCE_CONFLICTS.csv。
