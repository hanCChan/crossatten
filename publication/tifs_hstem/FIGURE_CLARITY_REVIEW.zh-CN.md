# 字号与图形清晰度精修审阅

本轮基于 ca42f20 的 12 页稿件，只调整图内字体、对比度、线宽、标注间距和局部算子排列。main.tex、supplement.tex、全部表格以及 figure_data/ 中全部文件与本轮基线逐字节一致。训练、模型推断、目标 IQ 读取新增均为 0。主稿 12 页，补充材料 6 页。

## 最终主稿的真实文字审计

下表是从编译完成的主稿 PDF 的图形区域提取的普通文字最小字号，单位 PDF pt，不是绘图脚本的 nominal fontsize。数学上下标单独记录；被转为路径的数学字形不属于文字 spans。

| 图号 | 修改前 | 修改后 | 当前页 |
|---|---:|---:|---:|
| 1 | 7.32 | 8.02 | 2 |
| 2 | 7.50 | 8.21 | 3 |
| 3 | 7.50 | 8.21 | 5 |
| 4 | 7.04 | 8.55 | 7 |
| 5 | 7.04 | 8.05 | 8 |
| 6 | 7.33 | 8.53 | 9 |
| 7 | 7.54 | 8.55 | 10 |
| 8 | 7.04 | 8.55 | 10 |
| 9 | 7.04 | 8.55 | 11 |

FIGURE_TYPOGRAPHY_AUDIT.json 保存每个文字 span 的 font、size_pt、color_rgb、bbox_pt、origin_pt、角色和字号判定。图形区域由源 PDF 与最终主稿内多个相同字形的实际 origin 匹配定位，字号直接读取主稿。普通文字底线为 8 pt，轴标题和架构主算子为约 9.5 pt，张量尺寸约 9 pt，混淆矩阵数字约 8 pt。数学上下标允许小于普通文字。自动阈值使用 0.06 pt 的提取容差；全部项目通过。

pdffonts、pdfimages -list、pdfinfo 的原始输出在 output/clarity_refinement/pdf_checks/。最终所有字体嵌入，无 Type 3，整篇栅格图片数量为 0，US Letter 612 × 792 pt。正文的 IEEEtran 字体设置保持原样。

## 逐图精修

- Fig.1：保留物理系统构图，加粗设备轮廓、增大标签；重复的源验证和目标接收机说明由现有 caption 承担。
- Fig.2：保留 overview、HStem backbone 和 local stage；HStem 加粗，感受野改为黑色数学下标，卷积参数明确标 k/s/p。后端拆为三个真实算子框，保留两层独立权重的 MHA。去除底部重复段落。
- Fig.3：保留全部精确索引、350 支持、256 步长和 94 重叠。加强依赖树线宽和节点，增大索引；Long-Patch 数字用黑色，HStem 及 +2.835 pp 用深蓝。
- Fig.4：保持离散 RX 点图和全部正负结果。扩大差异轴范围和上下间距，接收机改为水平标签，B200-mini-1 分两行。全部十个差值文字均执行渲染后边界检查，+6.02 与 −4.48 均位于坐标框内，间距见 receiver_annotation_bounds.json。
- Fig.5：保持 2×2、同一 0–100% 色阶和原有所有已显示数值；为 8 pt 数字扩大矩阵单元，淡化网格、统一标题，缩窄 colorbar。
- Fig.6：保留单栏两面板，将参数注释明确为 Ma/HStem 参数比 104×；标题移出坐标框。HStem 用蓝色粗体，其余模型名称使用近黑色；同会话吞吐和全部点坐标不变。
- Fig.7：六组原始配对线和条件区间不变。增大平均标记，均值数字置于顶部独立一行，避免压住个体曲线。
- Fig.8：四项效应与 BN×GELU 两条曲线不变；统一数字字号，interaction 注释置于曲线上方，图例边框统一为 0.55 pt。
- Fig.9：每模型仍为固定 fold 0、seed 201 的全部 2,000 个原有点，PCA CSV 的 SHA-256 完全一致；没有重算投影、挑种子、移动类别或删点。散点改为 alpha=0.85、s=7、linewidths=0，采用较深的十类颜色和不同 marker。逐层曲线加粗，刻度增大；条件 RX scatter 保持对数轴。

## 实际渲染与对照

pages_100/ 和 pages_200/ 包含主稿全部 12 页；figures_100/ 和 figures_200/ 是最终主稿内九张图的真实区域裁剪。100%/200% 分别采用 72/144 dpi 的逻辑 PDF 渲染，不代表设备屏幕的物理缩放。

figure_clarity_comparison.pdf 每图两页，分别给出 100% 和 200% 修改前后真实主稿裁剪，仍为矢量 PDF；manuscript_clarity_comparison.pdf 给出 12 页整页对照。自动字号检查不能代替作者审阅。

## 来源与复现

字体与嵌入规范重新核对了 [IEEE Author Center](https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/file-formatting/)。保留 Times New Roman 架构字体、Arial 实验字体。绘图审阅流程沿用 Scientific Visualization 技能，其软件来源为 [Kassis et al., Scientific Agent Skills, 2026](https://doi.org/10.48550/arXiv.2609.00065)；没有新增为论文的方法贡献或参考文献。

复绘：python export_vector.py --alternatives；python build_figures.py。编译：python build_pdfs.py。最终审计：python audit_figures.py。渲染和打包：python clarity_review.py --package。Overleaf 仍选择 main.tex、pdfLaTeX；正文只嵌入矢量 PDF，无需 PNG、Python、Inkscape 或私有实验文件。
