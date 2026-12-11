# 旧稿修改索引

当前本地 `main.tex` 已含98.628%及FR对照，不能沿用附件关于“仍为97.333%”的旧判断。本包逐字保存当前工作区main/supplement及其SHA-256，并标注与科研基线commit是否一致。没有改动正式英文稿。逐节行号见 `data/SECTION_REVISION_INDEX.csv`。

| 位置 | 处理 | 证据/新资产 |
|---|---|---|
| 文档类与页边距 | 经TMC模板选择器核对Computer Society期刊模式；移除当前正式稿的手工geometry边距覆盖，勿用压字距/负间距凑页数；作者信息按提交系统要求处理 | references/TMC_FORMAT_AND_FIGURE_GUIDE.zh-CN.md |
| 标题、摘要、引言 | 重写适用范围；面向移动/异构接收端的资源约束问题，保留三项有证据的贡献；去除四数据家族/七任务旧数量 | FINAL_RESEARCH_FACTS；C01–C05 |
| Related Work | 保留RFFI原文，明确CvT、Early Convolutions已研究卷积embedding；不声称首次CNN+Transformer；区分受控RF计算分配研究 | references/RELATED_WORK_BOUNDARIES.zh-CN.md |
| 系统模型及RF五视图 | 保留数学定义，补明Wi-Fi前端与跨位置/日期任务；支持只在冻结BN五视图卷积路径上定义 | FINAL_MODEL_AND_TRAINING；fig1/fig2 |
| Jacobian与仿射对照 | 保留共同H0、推理态BN、局部一阶近似；FR不可画作纯仿射LP；删除从表达差异直接推出不变性的措辞 | C08 |
| Experimental Setup（当前约195行起） | 五独立数据集/六条目/八任务；OSU单B210不是跨RX；更新全部外部配置及家族数 | FINAL_EXPERIMENT_RESULTS；METHOD_COUNTS |
| Main Results | 用最终八任务表替换七任务表；保留OSU和三项负FR差异；展示TIFS22大SD | fig3；tables/main_results.tex |
| Ablation | 正文用S60/S61；历史BN、LP、PCA和CI移补充，标明去GELU的H3未执行；不能仅换总准确率继续复用旧图 | fig5；FINAL_ABLATION_AND_MECHANISM |
| Resource Cost | 明确95.028M与94.766M的计数差别；不同计时边界分面；承认OSU更快的集中式对比基线 | fig4；计量协议原文件 |
| Confirmation（当前约286行起） | 用既有74产物哈希验收替换“in progress”，保留历史接触；不新增保护IQ读取 | FROZEN_REUSE_VERIFICATION |
| OSU机制（新增小节） | 完整A2与no-CFO配对；办公室收益和室外损失并陈，标明事后开发实验 | fig6；OSU六次封存 |
| Discussion/Conclusion | 移动系统意义与已测GPU代价分开；不把GPU结果包装为手机能耗测量；陈述适用边界 | LIMITATIONS_AND_DISCLOSURES |
| Supplement | 更新TIFS22旧“三方法/repair running”、保护确认pending、历史MAC/TF32等状态；保留失败种子及类集合F1约定 | 原supplement快照；最终资格与预测审计 |
| Code Availability（当前末尾） | 更新为实际事实分支exp/s65-final-experiment-acceptance与基线commit；不要继续写writing/tifs-hstem-submission | SOURCE_INDEX |

附件提到的“13页旧PDF”未作为本轮可读取的PDF文件提供，未虚构其逐页审查。以上索引以本地实际TeX为准，不把现有未提交编辑与GitHub旧稿混为一份。Claude可直接读取 `sources/publication/tifs_hstem/` 两份正文快照。
