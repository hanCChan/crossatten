# HStem TIFS 投稿审阅清单（2026-12-01 补充）

当前为可编译的导师审阅版，尚不能认定科学证据已足够或正式署名已完成。主稿 13 页、补材 6 页，9 张主图、8 张主表；正常 IEEEtran 10 pt、一英寸边距。实际重编译结果记录在 MANUSCRIPT_CONSISTENCY_REPORT.json。

冻结 Native HStem 97.333% 与配对 tokenizer 会话 97.335% 分开；Long-Patch 94.500%，六组配对平均差 2.835 pp，条件区间 [2.253,3.530] pp。没有加入未运行 S46/S47 的准确率，没有改冻结预测、几何指标或绘图输入。

| 项目 | 当前状态 |
|---|---|
| S45 数据审计 | D 盘找到 OSU 根目录，50 份历史双 RX 与元数据摘要全吻合；449 份本地记录中额外配置已有历史结果。物理处理 gate 未通过。 |
| S46 计算匹配 | 唯一候选已实现，6 组 CPU 合成检查通过；参数 −1.212%、Conv MAC −0.164%。末层秩≤56 等差异仍在；正式训练 0 次。 |
| S47 独立采集复现 | 4 种 25 分类模型合成接口/梯度通过；24 次预算为草案，未冻结、未运行。历史 OSU 不冒充新盲测。 |
| 关联 OOB | 2026-12-01 拒稿且禁止 IoT-J 重投已确认；HStem 新稿/重投分类由通讯作者据实核实。 |
| 论文工程 | 只补可核验的训练细节、语法和 Availability 分页；不重绘整套图，不写新科研结论。 |

本轮源域 IQ 审计读取 75 个 RX1 历史训练窗口；RX2 与额外数据波形解码 0、科研模型推断 0、正式训练 0。原始 IQ 字节另用于 50 文件完整性哈希，不能表述成本轮“未访问任何 IQ 字节”。Location HDF 仅查看结构/标签，未验证接收机暴露与物理身份，不分配新实验。

具体材料：../../research/s45_data_protocol/S45_DATA_PROTOCOL_AUDIT.zh-CN.md、../../research/s46_compute_matched/S46_COMPUTE_MATCHED_DESIGN.md、../../research/s47_independent_lora/S47_INDEPENDENT_LORA_REGISTRATION.md，以及 OOB_REVIEW_RISK_MAPPING.zh-CN.md。

待作者确认并执行：S46/S47 协议与实际预算；物理 gate 未完成项；HStem 真实作者、单位、通信邮箱、基金/无基金和全体作者同意；投稿分类及相应审稿附件。填入 author_metadata.tex 后必须重新编译核验页数。没有代为提交或联系编辑。
