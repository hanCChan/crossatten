# S60-A：Federated LoRa 单源外部基线补全

当前会话已明确授权：完成必要接口、源域协议和隔离检查后直接执行。新增Ma-SingleRX、FAN、IB-RFF，双方向、三个固定种子标签201–203，共18个阶段、12次从头初始化；IB从对应FAN权重继续。

## 数据及比较边界

完全继承S59已冻结的N210 A↔RTL、十类、每方向1,600源训练／400源验证／3,000目标包。标签映射、原始包行及哈希不变；N210 B/C/D不参与。源缓存逐文件SHA验证，目标模型读取须等待本轮全部18个阶段完成封存，不能只凭旧S59封存放行。
S59的两台目标RX已公开评价，本轮是既有协议下新增方法的冻结复验，不再称全新盲测；依然禁止目标数据参与训练、BN、学习率、超参、早停或种子选择。旧S58、S59与主稿保持冻结。不读取原Shen的Confirm或六台受保护RX。

## 方法与公开依据

Ma采用现有S42/S50的SpecSiamese网络、52×127谱图、CE+NT-Xent(temperature0.05)、原生TDL/Jakes/AWGN。原文[§VII-A单接收机实验及§VI-C训练设置](https://arxiv.org/html/2512.12070v1)支持单源信道实验，但其多接收机配对不能直接用于当前单源域。
这里固定同一源RX、同TX、不同原始包为正对，两个包分别独立信道增强，32个anchor形成64个输入。每个epoch遍历1,600个anchor，额外抽取1,600个同源mate；不把额外抽取说成新增独立包。保留“SingleRX适配”标识，不称未修改的多源Ma复现。Adam0.0003、batch32、weight_decay0，连续10次未改善减半LR、30次未改善早停，上限160轮。

FAN使用已锁定官方[IB-RFF实现](https://github.com/BeechburgPieStar/IB-RFF/tree/5a03a04da86c4bbf5cf90f41a55c268bf2152203)，完整保留SAF/FAF、DSCNN、dropout0.5。8192复点、patch512／stride256、embed128、10类为已有LoRa适配，非官方WiSig256点配置。输入RMS归一化，不强加我方A2或TrueIB。Adam0.001、batch128、无weight_decay，原生plateau factor0.1/patience5/minlr1e-6、earlystop10，上限200轮。
IB-RFF从同方向、同种子的FAN最小源验证CE权重开始，重新初始化原生优化器；损失为CE+0.004×官方normalized HSIC，sigma5。alpha0.004继承已有LoRa先验，不搜索目标最佳alpha。官方HSIC的CPU计算保留可微梯度，不detach；完整追踪初始化checkpoint SHA。
IEEE SPS的[方法说明](https://signalprocessingsociety.org/publications-resources/ieee-transactions-information-forensics-and-security/2026/09/information-bottleneck-driven-cross-receiver-rf-fingerprinting-physical-layer-security)明确其不依赖接收机标签，但公开主分支以WiSig配置为主，因此本轮仍如实标注LoRa输入适配。

## 源域检查与冻结

检查不同包正对、全模型有限梯度、形状、可微HSIC，以及模型／Adam／全部RNG的精确下一步恢复。固定seed201在每方向执行Ma和FAN各10轮源学习检查，共1,260次学习诊断更新，另有3次恢复接口优化步骤，权重均不进入正式阶段。短检查不等同于证明所有种子充分收敛。
正式配置、种子、原始source缓存、完整依赖和选模规则在本轮任何目标指标前绑定SHA。所有阶段只用最早最小干净源验证CE选权；source-collapse（源准确率≤20%且最大预测类别占比≥95%）单独标记，保留所有阶段和结果，不据目标结果救种子。所有阶段源训练／验证曲线及预测类别占比都报告。
每Ma阶段上限8,000更新；FAN/IB每阶段上限2,600更新；总上限79,200。早停后的实际更新和输入曝光单独统计；IB两阶段累计训练成本不得只计stage2。

## 评价与交付

18阶段封存后统一目标评价，和冻结S59四模型并列：HStem、FR、Long-Patch、Shen-CE、Ma-SingleRX、FAN、IB-RFF。本轮补完后外部方法为4种，不把FR/Long-Patch计入外部方法数量。
报告双向逐种子Accuracy/Macro-F1、逐TX、混淆矩阵、配对差、参数、MAC、B1/B128同步wall-time延迟p50/p95、吞吐和PyTorch峰值分配显存。不同方法保留原生表示和目标，因此属于完整方法比较，不冒充相同前处理的纯结构控制。两个RX不用于接收机总体显著性；三种子波动与历史目标暴露均披露。
自动保存逐轮断点和源日志。代码、登记及科研结果推送GitHub，权重与完整交付包保存在outputs；不修改原稿和历史实验数字。

## 正式登记前的源收敛修订

原10轮及40轮检查均完整保留：N210方向Ma单类坍塌，FAN也接近机会水平；不能将此前工程PASS当作收敛PASS。任何正式训练/目标评价前，固定seed201、双方向执行预先写入S60A_SOURCE_GRID.json的有限源网格：Ma初始LR 0.0003/0.0001/0.00003，FAN 0.001/0.0003/0.0001，各40轮；前30轮不触发plateau降LR。每方法按双方向最佳源CE均值选择一套全局配方，所有种子和方向一律使用，不据目标结果或逐种子救分。各候选、失败、更新与曝光保留。IB继承选中的FAN优化设置，从对应正式FAN源选权重开始。

正式阶段在第40轮以前不因早停退出，plateau从第31轮开始监控；上限和其后原生patience不变。每个源方向的选择检查准确率须大于30%、最大预测类别占比低于90%，仅作为启动学习门槛，不能代替全体正式种子的充分收敛证据。未通过则标记SOURCE_REVIEW_REQUIRED，禁止把崩塌基线自动发布为完成的强基线比较；B/C仍独立推进。
