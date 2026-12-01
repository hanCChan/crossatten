# S49 Outdoor_DiffTx 数据协议与训练登记说明

本轮准备 OSU 的四模型配对实验。S49 使用室外的不同发射记录子集。其与此前暂停的 Indoor_SameTx/S47 分开登记。基线稿件和 Shen、WiSig 冻结结果保留在提交 `14ce3bd08a7bf84317831ea7a1b32bfdba0c1e7c`。稿件暂不使用 S49 分类结果。

## 采集记录与身份依据

OSU 的说明描述了 25 台 Pycom 发射设备和两个 B210 的采集任务。Outdoor_DiffTx 的公开目录提供 RX1 和 RX2。两个目录各有 Device1–25 的原始 IQ 和 SigMF 文件。50 份元数据将两路信号描述为不同发射，日期均为 2022-04-27。每段为 20,000,000 个复采样点，采样率为 1 MS/s，标注载频为 915 MHz。两侧同号设备的发射机型号一致。单独的 RX 身份说明只出现在 Device1 两份元数据中，其余记录依据官方目录和文件声明路径。

这些信息支持按发射记录隔离，也支持在公开数据集标签下进行 25 类实验。SigMF 未列出硬件序列号、绝对起始时间和逐包 ID。记录级 Transmission ID 在各文件重复，不能用它做逐包配对。方法的外部有效性限定在这套 OSU 采集系统及两台 B210 的联合接收机与记录变化。

- [Outdoor_DiffTx 公开目录](https://research.engr.oregonstate.edu/hamdaoui/RFFP-dataset/LoRa-Dataset/Diff_Receivers_Setup/Diff_Receivers_Setup_Outdoor_DiffTx/)
- [OSU 数据集论文](https://arxiv.org/abs/2201.02213)
- [Wired_DiffTx 备选目录](https://research.engr.oregonstate.edu/hamdaoui/RFFP-dataset/LoRa-Dataset/Diff_Receivers_Setup/Diff_Receivers_Setup_Wired_DiffTx/)

## 共同信号与包处理

双向实验共享固定本地时间段。每台 RX 的 0–10 秒和 10.5–14 秒仅作为该 RX 担任源域时的训练、验证段。15–20 秒留给该 RX 担任目标域时的统一测试。两个间隔留空。两方向的目标后缀在全部 24 个模型及源日志封存后才能解码。下载校验仅对完整原文件字节计算 SHA-256，源端检测、带宽和频偏诊断的解码区间全部记录在 `S49_SOURCE_ACCESS.csv`。

包检测继承既有 1,024 样本周期、8 个上啁啾和后续下啁啾 SFD 守卫的处理。每个候选使用 8,192 样本前导窗口。完整窗口和 4,096 样本检测守卫均应留在所在时间段。按每段最早合格窗口保存接受坐标，近邻检测根据固定规则去重。给定 1 MS/s，1,024 样本周期和 125 kHz 的匹配啁啾对应 SF7。源段实体包探针对这组物理条件提供支持，统计适用于被检测到的窗口。没有真实发射包总数，接受数不用于估计检测召回率。频偏诊断用于理解源信号，协议保留原 CFO。

四个模型共享源包与目标包清单、RMS 与名义 ±62.5 kHz 频带。三个 tokenizer 使用共同的输入视图和 MHA 后端。Shen-CE 则在共同频带上计算 CIS，使用 25 类残差编码器。归一化与掩码只执行一次。没有依据目标分类结果选择校正、包或类别。

## 拟执行实验

训练矩阵为四个模型 × 两个方向 × 三个固定种子（5101–5103）。每方向从相应源接收机重新初始化 25 分类模型。三个 tokenizer 共享幸存参数初始化及样本顺序和噪声随机流。Shen-CE 使用自身初始化，保留相同训练例数和优化预算。每个训练样本类别权重为 \(N/(25n_y)\)，使用已登记的全部源训练包，无重采样。以源验证的 25 类等权交叉熵选 checkpoint。优化为 200 个固定 epoch、batch 64、AdamW、初始峰值学习率 0.001、权重衰减 0.0005、5 epoch 线性预热后余弦调度。AWGN 只加于源训练包。保留末尾未满批次，预算以每个方向实际包数计算。

主指标是 TX 等权准确率，首要对比是 HStem−CM-LP-FR。另报 HStem−Long-Patch、HStem−Shen-CE、包等权准确率、25 类 macro-F1、逐 TX、种子、方向与失败记录。两台 B210 对应两个物理 RX，不用多种子或包总数推断接收机总体显著性。任何方向出现缺类或非有限输出须同等记录。目标包不足的方向按预先冻结的覆盖规则报告，所有模型使用同一规则。

本轮仅准备数据、协议和模型接口。辅助的冻结原型实验可单独登记，其准确率与正式训练决策无关。Wired_DiffTx 保留作独立备选。本轮正式训练为零；作者确认协议后，按同一登记执行、封存和统一评价。

## 复核入口

从 Git 仓库根目录使用已安装 NumPy、SciPy 和 PyTorch 的项目 Python。原始 IQ 和原始 SigMF 保存在执行目录。以下命令重算证据，不启动正式训练。

    python research/s49_osu_outdoor/audit.py --execution D:/crossatten/.execution-s49
    python research/s49_osu_outdoor/models_25.py
    python research/s49_osu_outdoor/diagnose_coverage.py --execution D:/crossatten/.execution-s49
    python research/s49_osu_outdoor/register.py --paper2 D:/paper2 --llm4rf D:/llm4RF

重新下载时，可对首条命令加 --make-download-list，生成可供 aria2c 使用的续传清单。审计包中的脚本以 Git 仓库中的原始位置运行；包内 CSV 和 JSON 可直接查看。低覆盖复核坐标单列在 S49_LOW_COVERAGE_DIAGNOSTICS.json。
