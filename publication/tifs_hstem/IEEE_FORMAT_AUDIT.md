# IEEE TIFS 格式、数学记号与语言复审

## 当前结果

主稿 **13 页**，补充材料 **6 页**，摘要 **179 词**。保留 US Letter、10 TeX pt、双栏、正常缩进和现有边距。没有缩小字体、缩小页边距或使用负间距。LaTeX 无溢出、无未解析引用；全部字体嵌入、无 Type 3 字体、无栅格插图。

9 张主图、8 张主表和 1 个算法都有正文引用，首次引用按编号排序。29 个编号公式保留，支持递推和中心公式仍为 (14)/(15)，引用由 LaTeX 自动生成。第 9 页的混淆矩阵与成本表采用常规浮动设置，末尾不再夹带孤立正文或章节标题。

## 基线核对

本轮工作基线为 Git 提交 `d6582729dd054160b75a2a2fa4185ae54c3c9966`。本地 PDF 与该提交中的 PDF 字节一致。审阅意见记录的 SHA-256 为 `52a22d97be00ca4d843f05e7b3429812bbefed8e5927aa0dee5b2fecb6a27946`；本地基线为 `5ea03db75f00a5ebd4f3ebb00672868099ef68dda84ef4afffbfe96550377f40`，两者不同。本轮附件仅提供审阅文本，未提供能匹配前者的 PDF，因此不能宣称核对过那份 PDF 的全部页面。本轮逐项核查意见在现有源码中是否成立，再修改当前 Git 版本。原稿、PDF 和差异保存在 output/notation_audit/。

## 完成的更正

- 关键词按字母排序；补 Fig. 1、Algorithm 1、Table V 引用；正文统一 Fig.；表题去掉末尾句号。
- Fig. 2/3 的独立卷积参数使用逗号；Fig. 3 说明零基、双端包含索引，统一 H0--H4 与正文矩阵记号。仅更新这两张结构图的文字和 Fig. 7 的 CI 标签，其余主图没有重新生成。
- 接收信号、传播条件、卷积、虚数单位和输入向量完整定义；TX 31--40 按冻结代码映射到 0--9，预测统一使用源验证选择的 theta*。
- 五视图定义补齐 DFT/逆变换、逐元素乘积、指示函数、有限求和、自然对数、样本均值/标准差及 atan2。
- 特征矩阵与向量化输入/输出分开：u 为 262,144 维，两个 tokenizer 的向量输出为 2,048 维，Jacobian 为 2,048 × 262,144；vec 的次序明确为位置优先，属于等价坐标约定。卷积线性算子及其矩阵、BN/GELU 导数、分组偏置和逐点偏置均补齐。
- Attention 的位置、投影、偏置、头维度和独立 LN 定义完整；两个块的权重仍独立。卷积 MAC 说明分组数与计数范围。几何分析补齐三层质心及散布含义，并按实际零基类别集合求全局均值。
- 修复 token 数量、affine HStem 比较主语、吞吐倍数、训练/验证划分和 rank 上界的措辞。合并重复效率段落，保留单包较慢、负 RX 差、跨模型 PCA 不可直接比较及含零 CI 等事实。
- macro-F1 按每个 RX/种子的十类 F1 计算，零分母取零，再对三种子和十 RX 等权平均；Native/Strict-IB 的 HStem 复用同一冻结预测。CI 不改成独立训练种子的区间。
- WiSig 为 25 MHz；V0/V1 都使用 Days 1/2，分别训练 12 RX、评估六 RX，明确全部 RX ID、两个种子与相同内容的正负九点裁损/补零比较。补充材料删去主表重复的四行成绩，腾出的空间用于该真实协议；数字仍完整保留在主表和源表格中。
- Kaiser 姓名已正确渲染为 Ł. Kaiser；期刊及会议名称缩写，两个文章编号使用 Art. no.。印刷月份仅在已验证元数据给出且年份一致时加入。全部 33 条参考记录保留来源；32 条公开文献沿用上一轮核验的出版者/DOI 原始元数据，OOB 拒稿状态见 OOB_STATUS.json，HStem 投稿分类仍待通讯作者核实。专有标题只保护大小写，没有改写题名。
- 数据代码入口以可见 GitHub URL 和实际分支给出，和前轮已获授权的代码发布位置一致。

## 审计文件与工具边界

NOTATION_AUDIT.csv 有 40 行，覆盖所有 29 个编号公式，记录对象、维度、原页码、定义位置、代码来源及符号复用。GRAMMAR_CORRECTIONS.csv 包含主稿、补充材料、算法和图中标签的 34 个最终前后对照块；正文页码按原 PDF 短语匹配，跨页块最多列两个主要页。REFERENCE_AUDIT.csv 逐条保留原第 13 页的参考文献文本、最终文本、问题类型及来源。完整主稿精确差异另见 revision.diff。

运行了 ChkTeX、codespell、Vale/write-good、pdffonts、pdfinfo、pdfimages 和 PyMuPDF。codespell 通过。ChkTeX 保留全部原始提示；其连字符、缩写后非断空格和命令空白建议需结合 RF 术语与 IEEEtran 判断，不把每条警告认定为语言错误。Vale 共有 33 条风格提示，逐项上下文与保留理由在 LANGUAGE_TOOL_REVIEW.csv；禁用要求排除所有 be 动词的 E-Prime 规则，因为它不适用于数学定义。Vale 不是完整语法证明。全部稿件检查在本地完成，网络只用于取得官方规范、公开规则和工具，未上传未发表稿件到语言服务。

## 仍不能代填的信息

尚未收到 HStem 真实作者顺序、单位、通信作者邮箱、基金或无基金确认，OOB 于 2026-12-01 被 IoT-J 拒稿已确认；HStem 投稿分类仍待通讯作者核实。本版是可编译的导师审阅版，不能标为最终署名投稿版。补齐真实信息会影响首页与页数，必须再次编译确认主稿不超过 13 页。未修改模型、权重、预测、冻结绘图数据、评价协议或统计结果；本轮新增训练、推断、IQ 读取均为 0。

## 核验依据

- [IEEE SPS 初投稿规范](https://signalprocessingsociety.org/publications-resources/information-authors)：本轮重新查阅，Regular Paper 初稿最多 13 页，署名与参考文献计入。
- [IEEE Editorial Style Manual](https://journals.ieeeauthorcenter.ieee.org/wp-content/uploads/sites/7/IEEE-Editorial-Style-Manual-for-Authors.pdf)：关键词、图表引用、数学及表题标点；这些编辑规范与期刊初投稿页数要求分别核对。
- [IEEE Reference Guide](https://ieeeauthorcenter.ieee.org/wp-content/uploads/IEEE-Reference-Guide.pdf)：官方入口重定向到 IEEE 维护的文档；通过纯文本导出核对文章编号与缩写方式。
- [IEEEtran 官方类与参考文献样式](https://www.ctan.org/pkg/ieeetran)：保留现有本地官方类文件和样式。
