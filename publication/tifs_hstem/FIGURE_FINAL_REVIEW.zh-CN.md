# HStem 最终科研插图审阅

本轮以实际工作区版本（本地 HEAD 417954b，含此前未提交的新图）为基线，先保留 before/，再重绘九张正式插图。新增训练、模型推断、目标 IQ 读取均为 0。原冻结证据读取机制和结果表保持不变。主稿 12 页，补充材料 6 页。

## 设计与实际渲染

| 图 | 构图与本轮选择 | 实际主稿页 |
|---|---|---|
| 1 | 单栏物理系统图：设备、数据库、特征模型分开绘制；数据实线、权重虚线 | 2 |
| 2 | 选 A：横向 overview＋大面积 HStem tensor backbone＋重叠卷积 stage；B 为竖向主网。两套均实际渲染 | 3 |
| 3 | 共享输入、相同向上计算方向；真实索引 fan-in 与统一支持轴，突出 +2.835 pp | 5 |
| 4 | 空心分组点，不跨 RX 连线；下方保留三台不利 RX 及折分界 | 7 |
| 5 | 新增四模型 2×2 混淆矩阵，统一 0–100% 行归一化色阶；格内标注≥0.5%的非对角项和全部对角项 | 8 |
| 6 | 单栏两面板紧凑效率图；真实对数参数轴、同会话吞吐，标注 104× 和 1.96× | 9 |
| 7 | 六组配对完整保留；按 fold 使用蓝实线／橙虚线；实心均值和条件区间明确 | 10 |
| 8 | 四个机制对照误差线＋四格 BN–GELU 均值，直接标注 +1.350 pp 交互 | 10 |
| 9 | 上部 Jw/Jc/条件 RX scatter，下部固定首 cohort 的两模型全部样本级 PCA | 11 |

坐标轴四边、向内刻度、细灰网格及白底细框图例统一。方法颜色与结构算子颜色分开。没有生成额外观察点、平滑曲线、Pareto 曲线或假误差条。结构图由人工坐标 SVG 与 Inkscape 导出，实验图由冻结证据和 Matplotlib 生成。

## 参考图的实际可访问范围

已下载并查看渲染页面：

- [Early Convolutions](https://arxiv.org/pdf/2106.14881) PDF 第2页：相同后端下直接／多层 stem 的统一语言，应用到 Fig.3。
- [CvT](https://arxiv.org/pdf/2103.15808) 第3页：overview 与模块放大、不同分辨率张量，应用到 Fig.2 A。
- [T2T-ViT](https://arxiv.org/pdf/2101.11986) 第3页：重叠窗口及逐层重组，应用到局部 stage。
- [ConvNeXt](https://arxiv.org/pdf/2201.03545) 第3页：分项机制对比的紧凑组织，应用到 Fig.8。
- [EfficientNet](https://arxiv.org/pdf/1905.11946) 第1页：模型大小与精度的直接编码，应用到 Fig.6，未连接离散基线或制造前沿。
- [Shen TIFS 2023](https://arxiv.org/pdf/2207.03001) 第6–12页：完整科研坐标、分面曲线、统一混淆矩阵，应用到 Figs.4–9。
- [Attention Is All You Need](https://arxiv.org/pdf/1706.03762) 第3–4页及 [Ma](https://arxiv.org/pdf/2512.12070v1) 第3、5、6、11页：算子功能配色、残差、物理场景和定量图。

ASA 和 IB-RFF 的 DOI／作者仓库可核验，但本次环境未取得可读原文 PDF，当前消息也未附实际截图文件。因此其视觉要求按用户提供的具体描述执行，**不声称本轮逐图查看过这两篇原图**。没有复制任何参考图。references/ 保存可访问论文的页渲染与哈希。

## 新增混淆矩阵的证据

HStem／DANN／CE 来自冻结历史提交的 confusion_pairs.csv 与 per_tx_rx.csv，逐 TX、RX 核对正确数＋非对角错误数等于包数。Ma 来自 S42 的30个 NPZ；全部先核 SHA-256，再核对相同 S24 参考的 rows/y、形状、类别计数和有限 logits。

| 模型 | 正确 | 错误 | 累计预测 | 准确率 |
|---|---:|---:|---:|---:|
| Shen-CE | 56,121 | 3,879 | 60,000 | 93.535% |
| Shen-DANN | 56,525 | 3,475 | 60,000 | 94.208% |
| Ma | 57,534 | 2,466 | 60,000 | 95.890% |
| HStem | 58,400 | 1,600 | 60,000 | 97.333% |

每个类别累计6,000次预测；重复种子是训练重复，不是独立采集。HStem 相比 Ma 减少866次错误；主要定向改善为 TX 35→32（减少 526 次）、TX 37→38（减少 284 次）、TX 39→38（减少 199 次）。相同包事件中 HStem 正确／Ma 错误为 2,172，反向为 1,306，共同错误为 294。这描述错误差异，不代表新集成模型或新的显著性结论。完整计数、行归一化值、逐 RX 矩阵及变化表在 figure_data/。

## PCA、支持几何及协议

PCA 使用原有 L2 normalization、mean centering、eigh 和 deterministic sign 规则。两模型均固定 fold 0 / seed 201，各2,000个真实 source-validation 包；没有挑选更漂亮的种子或人工移动类别。原始 NPZ 哈希、坐标文件哈希见 pca_packets_provenance.json。不同模型独立 PCA 坐标不可直接比较距离，Jw、Jc 和条件 RX scatter 保留全部六 fits 的原维度定量结果及中间层反例。

HStem 第四层仅 affine Conv1D；前三层为 BN/GELU。支持 11→18→46→158→350，步长256，重叠94，首中心127.5，token0 [-47,302]，token1 [209,558]。这些是五视图卷积路径坐标，不是独立物理 IQ 样点。Native 97.333% 与匹配 GPU 97.335% 保持不同会话。

S29 主稿支持的是固定频偏与等内容时移压力端点；本轮未把端点插值为扫描图，也未纳入后续 WiSig 失败实验，保留原 WiSig 表。

## 排版、核验与外部图接管

新增 Algorithm 1 为真实预处理、tokenizer、attention、CE、源验证选择和冻结推断摘要。超参数表分类为 Data/Model/Training/Platform。为保持12页，压缩重复解释约1,077词，未缩正文、未删公式或原有结果表，保留原引用。

figure_manifest.json 定义单／双栏尺寸。vector_audit.json 根据真实 IEEEtran includegraphics 的请求尺寸计算缩放后字号；检查字体嵌入、Type3、位图、引用与 overfull。数学下标允许小于普通标签字号。此报告为助手对实际渲染的视觉审阅，自动检查不等于独立审稿或期刊接收认证。

approved_figures.json 当前均为 pending_review；没有伪称用户已确认。若记录 author_approval=confirmed 且 allow_regeneration=false，两种构建器会核对 SVG/PDF 哈希并跳过；哈希不符会停止，避免覆盖外部确认稿。

## 复现

```text
python export_confusion_matrices.py       # 仅已有预测/CSV，不运行模型
python export_feature_visualization.py    # 仅固定冻结坐标/特征哈希
python export_vector.py --alternatives
python build_figures.py
python build_pdfs.py
python audit_figures.py
python build_review.py
```

发布的 formal SVG/PDF、样本 PCA 坐标、计数表及 frozen_plot_inputs.json 足以离线复绘图稿；两个正式绘图入口自动核验便携输入的 SHA-256，无需 Git 仓库或私有 NPZ。重新运行原始导出入口仍需本地已登记的预测或 handoff 文件。Overleaf 包使用预导出的 PDF，不依赖 Python、私有数据或绘图程序。

## 绘图审阅软件来源

本轮使用本地 Scientific Visualization v1.4 的数据完整性和导出审阅流程，来源：Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. [arXiv / DOI](https://doi.org/10.48550/arXiv.2609.00065)，已核对当前记录为v2。该引用仅记录辅助软件流程，没有添加为 HStem 的方法贡献。

IEEE 图形导出说明已查看：[尺寸](https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/resolution-and-size/) 与 [字体/格式](https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/file-formatting/)。本稿以实际 IEEEtran 栏宽为准；不把通用说明当作 TIFS 接收认证。
