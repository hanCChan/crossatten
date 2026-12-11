# TMC 图表与排版核对（2026-12-11）

目标期刊是 IEEE Transactions on Mobile Computing（regular research article）；不是附件中的TIFS。本交付仅提供论文事实、矢量图和表格，未改正式稿。

图形依据已读取的 IEEE Author Center 官方说明：

- 单栏3.5英寸（88.9mm），双栏7.16英寸（约182mm）；本包六幅主图均按双栏宽度制作。https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/resolution-and-size/
- 矢量投稿PDF，SVG作为可编辑源稿，不把SVG直接当作IEEE列明的投稿格式。推荐字体Arial/Times New Roman等；PDF嵌入字体，成图文字以约9–10pt为目标，少量次级注释为8.5–9pt。https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/file-formatting/
- 白底、实线框、细线、低饱和蓝/棕/灰；不用渐变、阴影、3D、装饰性AI图标。颜色同时配合形状/线型。柱图从零起，点图使用截取范围时在图注说明。所有误差条明确是种子SD，图6只显示均值并给底层SD表。https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/
- 模型图由矢量形状和文本重绘；科学数据图由CSV直接生成，无生成式图像用于数据表达。paper-banana在当前本地skill目录中未找到，因此没有声称调用它。

`reviews/figure_review.tex` 使用已安装 IEEEtran 的 `[10pt,journal,compsoc]` 期刊模式，未用geometry或负间距修改正文边距；这是一份图表阅读样张，不是已通过投稿检查的完整稿。正式模板应经 IEEE Template Selector 按TMC确认：https://template-selector.ieee.org/

TMC专属投稿页在本轮浏览中仅返回动态空壳/不可用正文，未把第三方转述的12/18页或收费数字当作已核实规则。暂以12页作为内部压缩目标，页数、初投稿/修回/终稿限制、作者信息/匿名要求和超页政策须在提交系统开放时复核；本包不宣称已完成这些规则的最终验收。

TMC论证应把异构/移动接收端泛化、资源开销、鲁棒性和适用边界连到移动计算问题。GPU批处理实验不等于实际手机/网关部署或能耗实测。本文不据此新增实验。
