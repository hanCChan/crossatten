# HStem TIFS 编辑审阅交付

本轮交付主稿 13 页、补充材料 6 页。论文数字、区间、训练种子及评价协议保持冻结；本轮没有训练、推断或读取目标 IQ。当前为导师审阅版。真实作者顺序、单位、通信邮箱、基金及关联 OOB 稿件当前状态仍需作者补齐，补齐后需重新编译并核对页数。

## Overleaf 使用

直接上传 `HStem_TIFS_Overleaf_PostReview.zip`，主文件选择 `main.tex`，编译器选择 pdfLaTeX。补充材料选择 `supplement.tex` 编译。所有需要的 TeX 输入、参考文献、IEEEtran 类文件和矢量 PDF 均在包内；编译不需要运行 Python、训练模型或安装 Windows 字体。`author_metadata.example.tex` 是署名填写样例，不是已经核实的作者信息。

`BUILD_VERIFICATION.json` 记录从独立 ZIP 解压目录编译的结果。主稿与补充材料全部页面的文字及 90 dpi 渲染像素均与本轮交付 PDF 相同。此检查在本地执行，尚未上传 Overleaf 服务。

## 完整审计包

`HStem_TIFS_PostReview_Audit.zip` 包含上面的 Overleaf 包、当前论文源文件、矢量图、冻结绘图数据、绘图代码、逐页预览和核对报告。根目录的 `EDITORIAL_FIGURE_TYPOGRAPHY_AUDIT.json` 是本轮最终字体审计；早期版本的同类报告不作为当前检查结果。

主要记录：

- `MANUSCRIPT_EDITORIAL_AUDIT.zh-CN.md`：修改及版式审阅说明。
- `MANUSCRIPT_CONSISTENCY_REPORT.json`：PDF 校验值、页数、数据一致性及待补信息。
- `REFERENCE_AUDIT.csv`：32 条公开文献的来源与核验记录，另有 1 条本地 OOB 稿件记录，其当前状态待确认。
- `ACRONYM_AUDIT.csv`、`EQUATION_REFERENCE_AUDIT.csv`：缩写和 29 个编号公式核对。
- `BASELINE_PRESENTATION_AUDIT.md`：外部基线及协议说明。
- `ENGLISH_BEFORE_AFTER.csv`、`output/editorial_audit/english_revision.diff`：最终英文修改前后对照。
- `output/editorial_audit/baseline.json`：修改前提交及全部冻结绘图数据的 SHA-256。
- `output/editorial_audit/before/`：英文对照所需的原始主稿、补充材料和参考文献。
- `output/editorial_audit/main_pages/`、`supplement_pages/`：全部 19 页渲染图。
- `supporting/OOB_IOTJ.pdf`：用户提供的关联稿件，用于本地编辑比较，不代表已确认其投稿状态。

## 代码入口

当前图形入口为 `build_figures.py`（统计图）和 `export_vector.py`（结构图 SVG/PDF）；`journal_figures.py`、`journal_schematics.py` 保存构图实现，`figure_data/` 保存冻结输入。PCA 坐标不重拟合，不人为修改类别间距。图形风格继续以用户审阅确认结果为准。

论文工程的核验入口是 `build_pdfs.py` 和 `audit_figures.py`。综合审计要求先有主稿及补充材料的本地编译产物；其表格来源核对还会读取原研究工作区中固定提交的证据。完整审计包没有重复装入整个研究仓库或训练数据，因此这些工程审计应在原 `tifs-hstem-submission` 工作树执行。Overleaf 编译不依赖该工作树。

Python 绘图依赖 NumPy、Matplotlib、Pillow 和 PyMuPDF，结构图导出需要 Inkscape；使用的版本记录在 `figure_data/software_versions.json`。正文检查另用 codespell、Poppler、latexmk 和 TeX Live。源图使用 Times New Roman/Arial；现成 PDF 已嵌入字体，不要求 Overleaf 安装这些字体。

包中其他 `prepare_*`、`refine_*`、`editorial_revision.py`、`condense_editorial_prose.py` 等是历史修订脚本，保留作过程记录；它们可能覆盖源文件，不是重新编译入口。正文和插图以本轮交付文件及最终审计报告为准。
