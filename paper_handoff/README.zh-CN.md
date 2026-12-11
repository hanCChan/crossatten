# 给 Claude 的读取入口

可先将 CLAUDE_READ_FIRST.zh-CN.md 交给Claude一次性阅读；它合并事实、结构训练、机制、修改索引、披露及投稿格式说明。独立文档仍完整保留。随后读取 CLAIM_EVIDENCE_MATRIX 和 FINAL_EXPERIMENT_RESULTS.csv；SOURCE_INDEX、FIT_PROVENANCE_INDEX、PREDICTION_FILE_INDEX 提供原始证据绑定。

图表：figures/ 提供六类主图 PDF/SVG 和 PNG预览；CAPTIONS.json给英文图注事实底稿。tables/为可直接引用的LaTeX片段。reviews/为IEEEtran期刊模式的图表样张、字体/矢量/视觉检查记录。不要将样张当作正式英文稿。

科研基线为 2a5a3c49，目标期刊为TMC。sources/publication/内是当前工作区正式稿的只读快照，其未提交差异单独标明；不把历史图的CI、混淆矩阵或表征图用于新权重。CPU参数形状核对不执行新推理/训练。大型模型权重引用远端归档，不包含原始IQ。分卷成员定位见data/S65_ARCHIVE_MEMBER_INDEX.csv；主归档与S49/S50的实时验收见references中的两份ARCHIVE_VERIFICATION文件。

复现交付包：在原仓库中依次执行 code/collect_evidence.py、code/export_parameter_shapes.py（CPU torch）、code/draw_figures.py、code/write_handoff.py、code/index_archive_members.py、code/verify_remote_archive.py、code/verify_and_package.py。归档核验需要既有GitHub读取权限，不执行上传；最终打包还需要已编译并渲染的reviews样张。原仓库/权重未提供时，可直接使用sources/与现成CSV/矢量输出；重新提取参数形状需要相应checkpoint。复现这些文件不要求新增训练。

此包的目标是组织已完成事实，正式英文写作由Claude据证据完成；不自动生成更强的科学结论，不添加训练任务。
