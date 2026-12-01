# HStem 数学记号与 IEEE 格式复审交付

当前主稿 13 页、补充材料 6 页，仍为导师审阅版。作者顺序、单位、通信邮箱、基金及关联 OOB 稿件当前状态尚待作者提供，不能冒充最终署名版。

上传 `HStem_TIFS_Overleaf_Notation.zip` 到 Overleaf，主文件选 `main.tex`，编译器选 pdfLaTeX；补充材料选 `supplement.tex`。该包已从独立解压目录编译，并核对全部页面的文字及像素。使用现成矢量 PDF，无需运行绘图代码、安装 Windows 字体或读取训练数据。

`HStem_TIFS_Notation_Audit.zip` 包含可独立编译的 Overleaf 包、更新后的论文和绘图源码、冻结绘图输入、全部页面渲染及审计。优先阅读本轮的 `IEEE_FORMAT_AUDIT.md`、`NOTATION_AUDIT.csv`、`GRAMMAR_CORRECTIONS.csv`、`REFERENCE_AUDIT.csv`、`ACRONYM_AUDIT.csv` 和 `FIGURE_TABLE_CALLOUT_AUDIT.md`。

`NOTATION_EVIDENCE.json` 记录冻结代码的提交、路径与哈希，以及核实的 TX 标签映射、WiSig 25 MHz 采样率、RX/Day 划分和种子。`NOTATION_CONSISTENCY_REPORT.json` 记录本轮检查结果；基线和完整差异位于 `output/notation_audit/`。审阅意见给出的 PDF 哈希与当前 Git PDF 不同，此差异已明确记录；没有假称二者字节一致。

本轮只改 Fig. 2/3 的局部符号与参数分隔符、Fig. 7 的 CI 标签，没有重新绘制整套图片。全部实验数字、种子、区间、原有 PCA 坐标及协议不变。补充材料删除与主表重复的四行成绩，但数据和源表文件仍在包内。

语言检查在本地使用 ChkTeX、codespell 和 Vale/write-good。工具提示不自动作为错误；保留提示及逐条理由。完整包附 Vale 配置及开源规则，未附工具二进制或 IEEE 手册全文。没有把未发表稿件上传语言服务。

绘图、表格和综合审计仍以原研究工作树的冻结证据为依据；独立 Overleaf 编译不依赖原工作树。Python 入口和运行环境见 `README_EDITORIAL.zh-CN.md`。`revise_notation.py`、`format_notation_references.py` 以及其他历史修订脚本保留用于审阅，不是重新编译入口，也不应盲目重跑。
