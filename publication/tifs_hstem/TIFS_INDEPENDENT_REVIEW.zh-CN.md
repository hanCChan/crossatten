# TIFS 投稿前独立视角审阅

本报告基于冻结统计、训练与评价代码、LaTeX 及编译稿，采用审稿人视角进行内部终审。

## 总体判断

可以进入作者确认和投稿准备。最有分量的结果是近似参数量、完全等 tokenizer 卷积 MAC 的对照中，HStem 在十台历史评估 RX 的均值和六次配对拟合中一致领先。论文以针对 RF 的渐进 Token 构造及受控对照建立贡献。现有证据支持特定扰动下的判别及决策表现，也报告具体的成本和 CFO 局限。

| 审稿问题 | 核查与判断 |
|---|---|
| 架构新颖性 | CvT、Early Convolutions、PVT 和 Tokens-to-Token 已研究卷积或渐进 Token 形成。本文以 RF 接收机变化条件下的几何、计算分配及持平预算结果建立贡献。HStem 与 CM-LP-FR 的实际覆盖和非线性布局仍有差异；单一机制的因果归因超出此实验。 |
| 等预算是否公平 | 参数接近，tokenizer Conv MAC 完全匹配，五视图、共享 CNN 和注意力后端统一。保留稀疏双段长核、初始化投影满行秩、实际 340/350 位置。对照结论限定在两个注册长投影及当前训练预算。 |
| 不确定性与数据暴露 | 两个互补接收机折与三种子有真实配对。条件区间按 RX 重采样，种子重复同一批包。十台 RX 已用于历史研究开发。独立采集能检验对新设备和会话的外推。 |
| 外部公平性 | 七个配置按共同包协议重现。Ma 使用无预训练版本；同协议的 ASKNet、Gul 结果仍有原协议适用条件，补材已标注。历史 HStem–Ma 区间跨零。 |
| 机制可信度 | BN×GELU 交互、线性化消融和最后一层判别性提供互补信息。扰动仅使用源验证包，flip 分母是各模型对自己的共同正确集合。CFO 和 B1 p95 逆向结果已进入正文。 |
| 可复现性 | 归档包含训练登记、选模和封存、逐 RX／拟合统计、所有干预和输入摘要。投稿 ZIP 提供可编译源和矢量资产。复验模型预测需要另行取得数据和权重。 |
| TIFS 范围 | 接收机变化下的物理层设备身份识别与信息取证／识别相关。闭集准确率没有量化认证、仿冒防护或开放集安全性。 |

## OOB 相关稿件与投稿手续

IoT-75211-2026 于 2026-12-01 被 IEEE Internet of Things Journal 拒稿，旧稿与其修订稿不得重投该刊。旧稿在冻结分类器通路上干预，诊断接收机敏感的带外依赖。HStem 比较重新拟合的 Tokenizer、计算分配、分类与特征表现。两稿共享 Shen 数据、RMS/TrueIB、五视图、局部 CNN 和注意力接口。TIFS 系统中的稿件分类和实质重合由作者确认。如果依 IEEE SPS 规则属于曾拒稿件的重投，按规定提供此前审稿意见全文、回应和披露，并核对既往投稿历史及重投次数规则。旧稿及拒稿信由作者通过投稿系统按要求提供。

SPS 常规初投稿采用 10 点双栏，通常至多 13 页（含参考文献），补材通常至多 6 页。TIFS 使用单匿名审稿。编译包提供作者元数据模板。作者确认姓名顺序、单位、联系邮箱、基金、共享权限和既往稿件披露后，需再次检查 PDF 页数并补齐投稿文件。

- [IEEE SPS 作者指南](https://signalprocessingsociety.org/publications-resources/information-authors)
- [TIFS 期刊范围](https://signalprocessingsociety.org/publications-resources/ieee-transactions-information-forensics-and-security)
- [SPS 深度学习可复现性要求](https://signalprocessingsociety.org/sites/default/files/uploads/publications_resources/docs/Guidelines__deep_learning_submissions.pdf)
- [CvT](https://arxiv.org/abs/2103.15808) 和 [Early Convolutions Help Transformers See Better](https://arxiv.org/abs/2106.14881)
