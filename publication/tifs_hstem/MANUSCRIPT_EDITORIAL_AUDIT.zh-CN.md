# TIFS 稿件英文与科研表达终审

本轮基于 74e6084 的清晰度精修稿，完成英文、基线展示、缩写、公式、参考文献和投稿版式审阅。论文工程阶段新增训练、推断和目标 IQ 解码均为 0；另行 S45 源域审计见其独立读取台账。figure_data/ 的全部文件逐字节保持不变。没有修改冻结模型、预测、准确率、区间或实验协议。

## 当前交付状态

- 主稿 **13 页**，补充材料 **6 页**；US Letter、IEEEtran 10 pt、双栏。没有缩小正文，没有负 vspace 或压缩浮动体间距。
- 依 [SPS Information for Authors](https://signalprocessingsociety.org/publications-resources/information-authors) 使用左右 1 英寸版芯并将页眉计入顶边距。底边留 1.05 英寸，以容纳最后一行字形的下伸部；两份 PDF 的实际文字边界记录在 MANUSCRIPT_CONSISTENCY_REPORT.json。
- 摘要 **179 词**，可独立阅读；重新提出问题、方法、匹配结构增益、准确率/效率和受控跨波形结果。
- 所有字体嵌入，无 Type 3，两份 PDF 栅格图片均为 0。数学上下标与表格小型大写按正常模板处理。
- 现稿可交导师审阅，**尚不标为可正式提交**：未收到 HStem 作者顺序、单位、通信邮箱、基金，以及 HStem 的新稿/重投分类。不能把另一份 OOB 论文的署名直接认定为 HStem 的作者顺序。正文不填虚构名字或 `Anonymous working draft`。

## 英文与叙事

摘要和 Introduction 围绕跨接收机硬件异构、局部 token 构造及 HStem 的三项贡献重写。Related Work 增加 Early Convolutions、Tokens-to-Token ViT 和 GELU，明确分层卷积是已有架构思想，本文的贡献是 RF 构造与匹配条件下的实验分析。

Performance Evaluation 直接呈现最高观测均值、RTL 接收机收益、混淆模式、参数和吞吐优势。移除正文中的 hash-verified logits、revision-pinned evidence、designated session、ensemble 防御性说明。保留含零区间、三台不占优接收机、TX 38 的不利结果、中间特征的反向排序，以及实际成本测量边界。

Discussion 与 Conclusion 分开。Discussion 保留闭集、对齐、历史开发接收机和独立采集边界；Conclusion 以结构收益和效率发现结束。WiSig 只支持受控频偏/时移鲁棒性，天然输入差值区间仍为 [-0.22,1.91] pp。

## 七种外部配置与误差分析

Table IV 完整列出 Gul Federated、ASKNet、FAN、IB-RFF、Shen-CE、Shen-DANN、Spec+Siamese 和 HStem；所有已完成的 Native/Strict-IB 指标都保留。各列最高均值加粗，SD 不作为最优指标。七种外部配置的继承关系及资源差异均说明；未宣称七种独立 SOTA 方法。

HStem--Spec+Siamese 的 1.443 pp 区间 [-0.565,3.353] 保留。ASKNet 95.48% 仍只在补充材料原协议表出现；Native 为 65.092%。HStem Native 为 97.333%，配对 tokenizer GPU 评估为 97.335%，二者保持区分。

混淆矩阵错误数为 HStem 1,600、Spec+Siamese 2,466、Shen-DANN 3,475；相对 Spec+Siamese 降低 35.1%。正文增加 TX 35、32、37 的改善，并保留 TX 38 的反向结果。60,000 次预测重复使用包的说明仅在图注中给出。

## 缩写、公式与拼写

ACRONYM_AUDIT.csv 记录首次正文定义及上下文，涵盖用户列出的关键缩写和 Native/Strict-IB/TrueIB/P-H5×160。Strict-IB 的 IB 明确为 in-band，与 IB-RFF 的 information bottleneck 区分。

EQUATION_REFERENCE_AUDIT.csv 逐项记录全部 29 个公式。支持递推明确引用 (14)，中心坐标引用 (15)，Long-Patch 同时引用两式。Q/K/V、输出投影和 LN 增加层索引，两个 MHA 块权重独立；输出中间量 O_m 使公式在单栏内完整排版。除掩码定义移入紧随公式的正文、等价 sqrt(16)=4 及索引补齐外，数学内容保持一致。

本地 codespell 检查通过，科研词白名单保存在 SPELLING_WHITELIST.txt。未发现需要改写的真实英文单词拼写错误。修订主要属于语法、术语与风格，例如 aligned observation、K_l/b_l 定义、leaky ReLU、Stage 1–4、Learning rate、16 dimensions per head 和 Shen-CE/Shen-DANN。ENGLISH_BEFORE_AFTER.csv 给出最终源码的前后对应，english_revision.diff 提供完整差异；没有自动改写参考文献题目。

## 参考文献与关联稿

REFERENCE_AUDIT.csv 共 33 条：32 条公开文献通过 DOI 登记或出版者/作者原始仓库核验。补充完整作者和缺失出版信息，修正 Triad-GAN 作者 Jiahuai Mao、Length-Versatile 题目的 Toward、FedAlign 作者全名等。PVT/Swin 采用 DOI 登记的正式出版页码，开放版本页码差异保留在原始核验记录；没有猜测未获得的 DOI。

OOB 文稿题目和四位作者与本地 PDF 相符。引用暂按提供的未出版稿件处理，没有虚构期刊、稿号、接受日期或 DOI；其 2026-12-01 IoT-J 拒稿状态已核实，HStem 投稿分类仍需通讯作者核实。RELATED_MANUSCRIPT_DISCLOSURE.zh-CN.md 给出重叠范围和披露草稿。提供的 PDF 作为本地投稿支持附件准备，未代为投稿或联系期刊。

## 最终图形与版面审查

保持九张图的构图和真实数据。为适应一英寸边距，源宽改为 6.5/3.125 英寸，并补偿结构图字号，避免整体缩图使文字变小。局部更新 Fig.3 的 Stage 标签、Fig.4 的 Accuracy difference、Fig.7 的 training runs，以及 Fig.9 的控制名称；没有重算 PCA 或训练。

| 图号 | 当前页 | 普通文字最小实际字号 (pt) |
|---|---:|---:|
| 1 | 2 | 8.11 |
| 2 | 4 | 8.17 |
| 3 | 5 | 8.17 |
| 4 | 8 | 8.50 |
| 5 | 9 | 8.00 |
| 6 | 10 | 8.61 |
| 7 | 11 | 8.50 |
| 8 | 11 | 8.50 |
| 9 | 12 | 8.50 |

EDITORIAL_FIGURE_TYPOGRAPHY_AUDIT.json 来自最终编译 PDF 的真实 font/size/color/bbox spans。main_pages/ 和 supplement_pages/ 渲染全部 19 页，final_figure_crops/ 为九张图的实际区域。审阅以真实页面为准，自动检查不等于导师或期刊的科研认可。

## 交付与后续必填信息

主文件 main.tex、编译器 pdfLaTeX。Overleaf 包从独立 ZIP 解压目录重新编译并核对页面文字和像素，不依赖私有预测、模型或 Windows 字体。

正式提交前需补齐并重新编译：HStem 真实作者与顺序、单位、通信邮箱、基金/无基金确认；HStem 投稿分类与相应原审稿附件。补齐署名会影响页数，必须再次确认不超过 13 页。当前文件是完成技术编辑的导师审阅版。
