# S53：Shen TIFS 2022 静态与动态信道泛化验证

状态：**24阶段训练已全部封存，统一目标评价于2026-12-04 19:42:13完成。** 原协议和范围修订保留；结果及收敛限制见 `S53_RESULTS.zh-CN.md`。

基准提交为 `e03062204cc46ec0c5ef84415c19b2b9d4029fd7`。作者已授权数据检查通过后直接执行正式训练，并明确补充 IB-RFF、WaveMLP 等已有基线。本协议在查看任何 S53 本地目标识别结果前记录；实际数据 SHA-256、包清单和正式登记现已生成，见 `evidence/S53_DATA_FREEZE.json` 与 `evidence/S53_REGISTRATION.json`。

## 作者范围修订

作者于训练进行中明确要求 ASKNet 不参与当前对照。该方法尚未启动正式训练，当前尚无任何 S53 目标预测。原始 27 阶段登记保留不变，当前范围以 `evidence/S53_SCOPE_AMENDMENT.json` 和 `evidence/S53_ACTIVE_MATRIX.csv` 为准；更新上限为 294,540，减少 17,400 次更新。保留模型的配置、选模、初始化、增强和断点随机数状态全部沿用原登记。已完成的四组权重经哈希核验直接复用，CM-LP-FR seed5102 在已完成第93轮的断点后继续。

## 研究问题与适用范围

检验既定 HStem 结构及 OSU 源验证选择的 A2 策略在另一套静态、环境移动和发射机移动信道数据上的表现。保持当前论文、已有权重及历史结果；不搜索新 Tokenizer，不根据本数据集目标表现调整增强。单台 N210 的多场景实验支持信道泛化评价，不能作为新增多接收机硬件泛化证据。

## 数据身份与获得方式

- 数据：[IEEE DataPort LoRaRFFIDataset](https://ieee-dataport.org/open-access/lorarffidataset)，DOI `10.21227/qqt4-kz19`。
- 原论文：Shen et al., *Towards Scalable and Channel-Robust Radio Frequency Fingerprint Identification for LoRa*, DOI `10.1109/TIFS.2022.3152404`。
- 官方代码：[Openset_RFFI_TIFS](https://github.com/gxhen/LoRa_RFFI/tree/00948769c05487315b88b7edf40d903fcf8e5b7d/Openset_RFFI_TIFS)，版本 `00948769c05487315b88b7edf40d903fcf8e5b7d`。
- Ma 参考：[arXiv 2512.12070v1](https://arxiv.org/abs/2512.12070v1)，重点为 VI-A.2、VI-C、VII-A 和 Figure 9。

原始压缩包名为 `LoRa_RFFI.zip`，DataPort 页面显示 15.55 GB。该开放数据需要登录免费 IEEE 账户下载。当前匿名会话无法获得数据下载链接；登录信息不纳入代码、日志或提交。

只提取以下 11 份 HDF5；不访问之前保护的六台 Shen TMC 2024 RX 的 IQ。TIFS 2022 与 TMC 2024 的相同数字 TX 标签不能作为相同物理设备的证据。

| 用途 | 官方文件 | 条件 |
| --- | --- | --- |
| source | `Dataset/Test/dataset_residential.h5` | 住宅室内登记包，400/TX |
| D1 | `Dataset/Test/channel_problem/A.h5` | 静态 LOS |
| D2 | `Dataset/Test/channel_problem/B.h5` | 静态 LOS |
| D3 | `Dataset/Test/channel_problem/C.h5` | 静态 LOS |
| D4 | `Dataset/Test/channel_problem/D.h5` | 静态 NLOS |
| D5 | `Dataset/Test/channel_problem/E.h5` | 静态 NLOS |
| D6 | `Dataset/Test/channel_problem/F.h5` | 静态 NLOS |
| D7 | `Dataset/Test/channel_problem/B_walk.h5` | 周围物体移动，LOS |
| D8 | `Dataset/Test/channel_problem/F_walk.h5` | 周围物体移动，NLOS |
| D9 | `Dataset/Test/channel_problem/moving_office.h5` | TX 移动，LOS |
| D10 | `Dataset/Test/channel_problem/moving_meeting_room.h5` | TX 移动，NLOS |

预期为物理 TX31–40 的十台 LoPy4、单台 USRP N210、1 MHz 采样、125 kHz LoRa 带宽和每包 8192 个复数前导采样点。源文件 4,000 包，目标每场景 2,000 包，共 20,000 包。正式以文件内容核验，不能据说明文档伪造实际计数。

官方加载器将 `data` 的前 8192 列恢复为 I、后 8192 列恢复为 Q；原始标签 31–40 连续映射为 0–9。检查原始字节长度、SHA-256、所有 HDF5 数据集形状和类型、文件属性、标签覆盖、有限值、非零能量及模型实际接收的 float32 包哈希。源与目标的任何重复输入均停止本轮登记，不能悄悄剔除。

若源文件提供记录／会话／时间戳信息，先制定记录隔离划分，程序会停止默认包级划分。否则每类按原文件行序，前 360 包训练，后 40 包验证，共 3,600/400 包；此时明确为包级隔离，不能称会话独立。Ma 未公开可复现的源验证包清单，因此此方案是基于公开协议的本地复现，与其每类 400 包训练不完全相同。所有方法使用相同包清单。

## 扩展后的方法与预算

各方法三个固定种子 `5101/5102/5103`。共八种报告方法、24 个训练阶段；IB-RFF 第二阶段从对应 FAN 第一阶段选中权重继续训练，因此是 21 次随机初始化及三次有登记依赖的第二阶段训练。

| 方法 | 参数张量元素数 | 每阶段最高 epoch | 原包 batch | 每阶段更新上限 |
| --- | ---: | ---: | ---: | ---: |
| HStem-MHA | 133,690 | 200 | 64 | 11,400 |
| CM-LP-FR-MHA | 134,190 | 200 | 64 | 11,400 |
| Long-Patch-MHA | 138,346 | 200 | 64 | 11,400 |
| Ma Spec+Siamese | 13,935,882 | 160 | 32 | 18,080 |
| Shen-CIS-CE | 13,442,954 | 500 | 64 | 28,500 |
| FAN-stage1 | 310,481 | 200 | 128 | 5,800 |
| IB-RFF-stage2 | 310,481 | 200 | 128 | 5,800 |
| WaveMLP-adapted | 594,442 | 200 | 128 | 5,800 |

总优化更新上限 **294,540**；其中九次内部 Tokenizer 训练固定完成 **102,600** 次更新。其余方法按各自源验证规则提前停止。ASKNet 按作者后续明确指示从当前正式对照移除。此前合成工程检查保留为历史证据，不计入本轮正式训练和评价。

三种 Tokenizer 精确复用 S51-C `train_final.train_epoch` 和 `physical.py`：A2 的 ±150 Hz CFO、全局相位、50% AWGN 0–50 dB／50% 原 Ma Channel、两个独立视图平均 CE、无一致性项；AdamW 0.001、WD 0.0005、5 epoch warmup 后 cosine、200 epoch。共用参数初始化、原包顺序及视图随机流配对，检查 HStem/FR/LP 参数量和共享初始化哈希。

Ma 精确复用 S50 的 Log-STFT、同一包的两次独立 Channel 视图、CE+NT-Xent（温度 0.05）、Adam 0.0003、10 次无改善减半和 30 次无改善停止，最高 160 epoch。只用源验证 CE 选 checkpoint。

新增基线直接沿用已有审计版本，不由目标表现重新选配置：

- **Shen-CIS-CE**：现有 TMC 2024 CIS/CE 骨干的单源闭集适配，无接收机对抗头；SGD 0.001/momentum 0.9，最高 500 epoch；训练 AWGN 0–49 dB，源验证固定同范围的一次噪声实现，plateau 10 次乘 0.2、最小 LR 1e-6，20 次不改善停止。它不是 TIFS 2022 triplet+15NN 的原样复现；后者默认使用额外 TX1–30 预训练，与本轮仅指定源包训练的范围不同。
- **FAN/IB-RFF**：原作者 FAN，8192 点、patch 512、128 维、DSCNN、SAF/FAF；Adam 0.001，最高 200 epoch，plateau 5 次乘 0.1，10 次不改善停止。IB 第二阶段加载对应种子的 FAN 源验证最优权重，重新建立 Adam，原始归一化 HSIC（sigma=5、系数 0.004）与 CE。FAN 第一阶段直接作为一行对照，不额外重复训练。
- **WaveMLP-adapted**：版本 `1ade72d0082428db2087633a44ae533f1022ca22`，使用已存在的 PyTorch 适配器；8192 点输入、patch 2048、stride 1024、10 层可学习小波、kernel 32、10 分类。保留原生输入和 CE，Adam 0.001，最高 200 epoch，plateau 5 次乘 0.1，10 次不改善停止。明确是长度／类别适配，不能称原始 WiSig 协议复现。

FAN/IB-RFF、ASKNet 与 Shen 代码由 `24-lora-external-audit/UPSTREAM.json` 的固定提交及逐文件 SHA-256 约束。WaveMLP 要求固定提交且工作区没有已跟踪修改。完整方法保留各自输入频带、表示、损失与增强；只有 HStem、FR、LP 是共同输入和后端控制的结构比较。

## 冻结、恢复与目标访问

`dataset.py` 成功后生成真实的 `S53_DATA_FREEZE.json`、逐文件摘要及包清单。`execution.py register` 已生成初始实际数据绑定的 `S53_REGISTRATION.json`；后续范围通过作者修订文件绑定，包括全部任务、共享初始化、全部执行依赖的 SHA-256、工程检查摘要、场景、指标和诊断选择。数据缺失时拒绝登记和训练。

只使用源验证 CE 选择最优权重，严格小于才更新，完全相同的 CE 保留最早 epoch。每个完整 epoch 保存优化器、调度器及随机数状态，允许按当前登记恢复，不重新抽种子。各阶段保留配置、训练轨迹、最终 checkpoint 与 SHA-256。

全部 24 个保留阶段完成并验证权重封存后，才允许目标预测。原始目标数据的格式／重复包审计用于排除泄漏；它不产生识别准确率。当前 `active_protocol.target_arrays()` 的目标加载路径受24阶段完整封存校验约束。中断或不利结果不改变场景、设备、包清单与训练规则。

## 评价与固定诊断

逐方法／种子／场景报告 TX 等权准确率、Macro-F1、逐 TX 召回和混淆矩阵；汇总十场景、静态六场景、动态四场景、LOS 五场景、NLOS 五场景等权均值及最差准确率场景。报告三种子的均值、样本标准差与逐种子配对增益。种子波动描述给定设备与场景下的优化波动，不能当作独立物理接收机样本进行推断。

诊断固定 D1、D4、D9、D10，每类取各场景冻结行序的前十包，扫描追加 CFO `-200/-100/-50/-25/0/25/50/100/200 Hz`。报告全包决策翻转、干净正确包错误翻转和准确率，不能用此诊断重新选增强范围。源／目标前导的 1024 点重复啁啾相关相位仅估计模 `976.5625 Hz` 的主值 CFO（约 ±488.28125 Hz），不声称得到了 CFO 与定时各自唯一的真值。

训练完成后实测完整推理 B1/B128 的 p50、p95、吞吐及分配显存，沿用 S52 GPU 同步与测量边界；Tokenizer Conv MAC 单独报告。合成入口峰值显存不是正式效率结果。

## 当前证据与待完成项

`evidence/S53_ENGINEERING.json` 记录九方法合成 IQ 检查；五条代表性优化路径检查了 checkpoint/RNG 保存恢复后下一 epoch 的一致性，其余没有宣称已单独逐一验证。CUDA 的部分算子仍会给出非确定性提示，不保证所有未来 GPU 运行逐位相同。`S53_DATA_ENTRY_CHECK.json` 记录纯合成 HDF5 核验。所有这些检查的正式训练数均为零。

`references/S53_MA_FIGURE9.csv` 是 60 个原论文矢量柱形值；数值提取误差与舍入单独记录，不强加单次 2000 包实验的步长。原图裁剪、脚本及论文摘要均保留。发表值与尚不存在的本地 Ma 结果必须分列。

已收到原始 ZIP，11 份 HDF5 完成 CRC、SHA-256、标签、有限值、非零能量和全包查重检查，共 24,000 个唯一输入。源文件没有记录／会话字段，因此采用既定 360/40 包级划分。24 阶段正式登记已绑定实际数据、代码和工程检查摘要。真实训练、统一目标预测、固定CFO诊断、源收敛审计、正式效率测量和结果报告均完成；结果包另包含权重、预测及日志。未修改TIFS主稿或重画已确认风格的正式论文插图。
