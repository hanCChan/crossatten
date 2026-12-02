# S50 OSU LoRa 跨位置验证方案

## 冻结状态

数据核验已通过。共校验 127 份 20 秒原始记录，其中新增 48 份公开室内 IQ。3 份原始文件因重复排除，其中包括同一 TX 的副本，以及以 Device8 和 Device9 两个编号发布的同一二进制记录。逐设备合格源包数为 440–488。实际封存 **4,000 个源训练包、400 个源验证包和三个位置各 400 个测试包**。所有 5,600 个裁剪的 IQ 哈希唯一，源侧与测试侧没有共用原始记录。运行登记状态为 **READY_FOR_AUTHOR**，正式训练进度为 **0/12**。 [最终包数](S50_FINAL_COVERAGE.csv) · [重复文件清单](S50_DUPLICATE_RECORDS.csv) · [训练登记](S50_REGISTRATION.json)

## 研究问题

在单接收机条件下，按 Ma 等人的公开协议比较 HStem、CM-LP-FR、Long-Patch 和 Ma Spec+Siamese。主要看同批数据上的逐位置识别表现和推理成本。HStem 对 CM-LP-FR 和 Long-Patch 的差值分别检验计算匹配和直接长跨度投影。HStem 对本地复现 Ma 的差值衡量两套训练与推理流程的实际表现。研究对象是同一接收设置下的跨位置、跨信道识别，跨 RX 的证据仍来自 Shen。S49 Outdoor_DiffTx 是另一个有两个 RX、22 类、低训练包预算的研究条件，已在 e96fa7a 封存。

## Ma 的公开协议

Ma 等人的 §VI-A.3、Table I、§VII-A 和 Fig. 10 使用 OSU Public Dataset 2，Device1–10，单台 USRP B210，每设备 400 个训练包、每位置每设备 40 个测试包。论文描述在有人活动的室内固定位置、约 5 m、相同消息下采集训练包。它没有列出原始训练文件、包偏移、验证划分、包同步算法或 CFO 补偿。作者的公开代码与数据目录中，本轮未找到可对齐到 Fig. 10 的原始包索引。S50 使用 OSU 室内跨日记录重建训练集合，正式表述为 *replication based on Ma et al.’s public protocol*。OSU 采集团队确认 Setup 1 在有人活动的房间连续采集 5 天，所有设备从固定位置、约 5 m 发送相同消息。SigMF 给出 16 英尺，约 4.88 m。两篇论文描述的采集条件一致，支持选用该子集，仍无法确定 Ma 选用的日期组合、具体文件或包。S50 只用前导信号。 [Ma 公开全文](https://arxiv.org/html/2512.12070v1) · [作者出版目录](https://junqing-zhang.github.io/publications/) · [作者代码和数据目录](https://junqing-zhang.github.io/research/dataset-code/) · [OSU 采集论文 §III-A](https://arxiv.org/html/2201.02213#S3.SS1)

Fig. 10 属于 §VII 从头训练阶段。§VIII 的无监督预训练属于另一组实验。§IV 的正对对同一个原始包分别抽取信道和噪声，再以共享权重处理两种 log-magnitude STFT。信道使用指数功率延迟分布和 Jakes 模型，RMS 时延扩展 5–300 ns、多普勒 0–5 Hz、SNR 10–40 dB。已披露的训练目标是带温度 0.05 的 NT-Xent 加分类交叉熵。§VI-C 公布 Adam、初始学习率 0.0003、batch 32、验证损失连续 10 轮无改善时学习率减半、30 轮无改善时停止。 [Ma §IV、§VI、§VII](https://arxiv.org/html/2512.12070v1)

### Figure 10 的参考值

| 方法 | Location1 室内房间 | Location2 室外 | Location3 办公室 |
|---|---:|---:|---:|
| Spec + Siamese | 99.75% | 96.25% | 93.00% |
| CIS | 99.75% | 96.25% | 91.25% |
| CIS + Siamese | 99.75% | 95.25% | 91.25% |
| Spec | 98.25% | 95.75% | 90.25% |
| IQ + Siamese | 96.25% | 86.25% | 91.75% |
| IQ | 95.50% | 87.50% | 89.75% |

图中柱高由公开 v1 PDF 的矢量坐标换算，结果取到每 400 包一档的 0.25 pp，原始测量与脚本在本目录。正文 §VI-A.3 对后两个位置的名称次序与图不一致。OSU 的三组 SigMF 元数据与 Fig. 10 轴标签一致，正式输出采用房间、室外、办公室。图中的已发表数值只做参考，直接比较使用 S50 的本地 Ma 实现。 [Ma Fig. 10](https://arxiv.org/pdf/2512.12070v1#page=10) · [OSU 位置目录](https://research.engr.oregonstate.edu/hamdaoui/RFFP-dataset/LoRa-Dataset/Diff_Locations_Setup/)

## 数据与同步审查

- 本地数据包含 49 份室内源记录和 30 份位置记录，均为 20 秒、20,000,000 个 little-endian complex float32 IQ，合计 12.64 GB。训练本地库存每设备 195–249 个事件，合计 2,404 个。每个位置每设备 48–50 个，共 1,471 个。位置数据覆盖达到设计要求，训练侧需要补充官方室内 IQ。具体数量见 [本地覆盖清单](S50_LOCAL_COVERAGE.csv)。
- SigMF 的设备编号和型号用于 Device1–10 跨子集对应，Device4 和 Device5 为 FiPy，其余八台为 LoPy4，各子集的编号与型号一致。元数据及 OSU 文档标示 B210 与 915 MHz。十设备包含两个硬件型号，跨位置结果同时报告逐 TX 表现，便于辨认是否主要受型号差异驱动。官方器件清单和编号支持闭集标签对应，公开文件未提供设备或接收机序列号。源侧为 Day1–5，测试为同一天的三个位置。补采优先使用 Day1–4 的 IQ_2。官网 Day2/Device9 的请求返回 HTTP 403，改用同一 Device9 的 Day1 IQ_3 和 Day5 IQ_2。Device5 也补 Day5 IQ_2。若某个 TX 仍不足，按 IQ 序号、日期的固定顺序补其公开室内记录。目标 IQ 使用已有本地文件。源记录进行全文件 SHA-256 去重，同 TX 的源记录副本只保留一份，跨设备或跨角色的同一二进制全部排除。 [OSU 室内目录](https://research.engr.oregonstate.edu/hamdaoui/RFFP-dataset/LoRa-Dataset/Diff_Days_Indoor_Setup/)
- OSU 发布说明的配置为 SF7、125 kHz、1 MS/s，每 chirp 1,024 个样本。初检沿用 S07 的 1,024 样本重复性、8 连续上啁啾、SFD 下啁啾与最小事件间隔规则。固定同步用上、下啁啾的去斜频差估计采样偏移，在原始文件上重新切 8,192 点，检查修正后的上啁啾形状、SFD 和 CFO 模一致性，保留波形原有 CFO。所有四模型使用同一个对齐裁剪。对齐后的相邻包间隔中位数为约 0.4 秒，本地粗检跨块去除 1 个重复候选。3,875 个本地候选全部通过同步复核，校正量 0–506 点，相对去斜估计的残差绝对值均小于 0.79 点。逐事件 IQ 哈希均唯一。公开数据没有逐包发射真值，因此这些检查支持单一事件与同步质量，无法估算绝对漏检率。 [OSU 发布说明](https://research.engr.oregonstate.edu/hamdaoui/sites/research.engr.oregonstate.edu.hamdaoui/files/release_note_lora_datasets_final_oct2023_v2.pdf)
- 室内跨日及三位置子集有历史暴露。S45 审计记录了旧项目的跨日和位置 LOCO 结果。本实验是独立采集团队和采集系统上的复现，既有实验历史应随结果披露。S50 的固定预处理只读取测试 IQ 做物理检测、同步与校验。本轮未查看任何测试分类输出。 [S45 历史暴露审计](../s45_data_protocol/S45_DATA_PROTOCOL_AUDIT.zh-CN.md)

## 数据划分

Device1–10 映射至闭集标签 0–9。源候选按采集日期序号、录制序号、样本偏移排序，每设备选最早 400 个训练事件和最晚 40 个验证事件。验证是 S50 的预先固定选择，训练和验证事件分离，某些设备可来自同一记录的不同包。测试从每个位置、每设备的固定候选中按偏移取首 40 个。逐包 ID、原始文件 SHA-256、裁剪偏移和 IQ 哈希写入五份角色清单。算法需要所有类别全部达标。训练读取源训练/验证数组，目标分类只能在 12 次 checkpoint 全部核验和封存后统一执行。

## 训练登记

| 模型 | 参数量 | Tokenizer Conv MAC / 包 | 种子 | 每次更新上限 |
|---|---:|---:|---|---:|
| HStem-MHA | 133,690 | 42,467,328 | 5101、5102、5103 | 12,600 |
| CM-LP-FR-MHA | 134,190 | 42,467,328 | 5101、5102、5103 | 12,600 |
| Long-Patch-MHA | 138,346 | 2,916,352 | 5101、5102、5103 | 12,600 |
| Ma Spec+Siamese | 13,935,882 | — | 5101、5102、5103 | 20,000 |

训练矩阵为 12 次，优化更新上限 173,400。三种 Tokenizer 共享 TrueIB 与 5 通道 RF 输入、32×64 的 Token 网格、两层普通 MHA 后端、共享参数初始化和训练数据/增强流。采用 batch 64，最后不足一批保留，每轮 63 步，AdamW 以 0.001 为峰值学习率、weight decay 0.0005，5 轮预热后余弦下降，AWGN 0–50 dB，共 200 轮。

Ma 使用同批真实 IQ 包从头训练。每批 32 个独立原始包、64 个信道增强视图，每轮 125 步。采用冻结的本地 log-STFT 实现（矩形窗 128、步长 64、保留中央 52 个频率点），共享的 9 层主卷积 ResNet、512/256/10 全连接，按其文章使用 CE + NT-Xent。五条分数延迟支路、八方向 Jakes、STFT、batch 单位和最高 160 轮是本地实现细节，其中 160 轮继承已有的实现预算。调度和提前停止只看共同的干净源验证 CE。三种 Tokenizer 使用同一训练配置和 62.5 kHz 半带宽的 TrueIB 滤波。Ma 保留本地实现的 52 点中央频带、信道增强、目标与优化器。

GPU 合成输入已验证四种网络的有限梯度、十分类输出、配对共享初始化和 Ma 的同包独立增强。正式训练通过带注册 SHA-256 的独立作者授权文件启动，从已保存的完整 epoch 恢复。对每位置报告准确率、macro-F1、三种子均值和样本标准差，保存逐种子、逐设备、三个控制对的配对差值及混淆矩阵。B1 和 B128 推理从 GPU 上的 8,192 点 IQ 到十类 logits，FP32、关闭 TF32，报告 p50、p95、吞吐、峰值分配显存和硬件。包检测与同步是上述网络成本的共同上游，另行说明。

## 执行入口

从 crossatten 仓库根目录运行，保留现有模型依赖。Python 环境使用 NumPy、SciPy、PyTorch CUDA。下载用 aria2c。重算引用柱高用 PyMuPDF。

~~~powershell
D:/crossatten/.venv/Scripts/python.exe research/s50_osu_ma/finish_preflight.py --raw D:/paper2/data/raw/osu_lora --execution D:/crossatten/.execution-s50 --output D:/crossatten/.execution-s50/frozen
~~~

包数和完整性门槛通过后会生成冻结登记。收到作者确认后，执行端将作者与时间记录在执行目录的 S50_AUTHOR_AUTHORIZATION.json，字段为 author、authorized_at、author_confirmed 和 registration_sha256，末项绑定本次登记的实际 SHA-256。登记、数据与代码须与授权一致。

~~~powershell
D:/crossatten/.venv/Scripts/python.exe research/s50_osu_ma/run_experiment.py fit --bundle D:/crossatten/.execution-s50/frozen --execution D:/crossatten/.execution-s50
D:/crossatten/.venv/Scripts/python.exe research/s50_osu_ma/run_experiment.py evaluate --bundle D:/crossatten/.execution-s50/frozen --execution D:/crossatten/.execution-s50
~~~

评价入口先复核全部 12 组 checkpoint，再读取封存的三个测试分区。分别输出位置逐种子表、三种子汇总、逐设备表、HStem 配对差值和同口径实际推理成本。论文结果和 Overleaf 工程留待同协议结果产生后处理。
