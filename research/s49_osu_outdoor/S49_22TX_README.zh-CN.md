# S49-22TX 冻结登记与授权说明

本登记沿用 Outdoor_DiffTx，依据提交 5a5eb6291aeaae1fae00dfd678b21b87e879956d 中的源域检测证据。原 25 类审计和全部原始文件保留。本轮正式训练与目标波形解码均为零。

## 共同闭集

每台 RX 的源训练、源验证分别至少 12、6 个包。仅当某个 TX 同时通过两台 RX 的两个源块门槛时纳入。按此规则共同排除 TX10、TX18 和 TX19。其余 22 个物理编号升序映射到标签 0–21。训练、验证、目标和各方法使用同一映射。

| 源 RX | 训练包 | 验证包 | 每轮更新 | 每次拟合更新 |
|---|---:|---:|---:|---:|
| RX1 | 704 | 247 | 11 | 2,200 |
| RX2 | 710 | 248 | 12 | 2,400 |

四模型、双方向、固定种子 5101–5103，共 24 次和 55,200 次优化更新。保留末批。训练交叉熵的每样本权重为 N/(22 n_y)，按当前批次取加权损失的算术平均。源验证以 22 个物理 TX 等权，选择最早达到最低验证交叉熵的 checkpoint。包检测、预处理频带、CFO 设置、初始化配对、AdamW、增强和时间段遵循原方案。

源 IQ 核验复用正式数据加载函数，只读已登记的 88 个源块。目标段为两台 RX 各自的 15–20 秒，只有 24 份选定权重、源日志和运行配置校验通过且封存后才开放。源数据验证和合成恢复验证不涉及正式训练。

## 检查与评价

四个 22 类模型通过前向和梯度检查。三套 tokenizer 的共享初始化在六组方向与种子上逐一核对。HStem 与 CM-LP-FR 的 tokenizer 卷积 MAC 均为 42,467,328。密集 Long-Patch 为 2,916,352。

合成 CUDA 检查使用实际训练循环，在中途更新后跨进程恢复。核对源验证记录、选定权重、末态权重、AdamW、随机数状态、样本排列和 AWGN 流的逐值等同，并覆盖不满批次。所有样本为合成数据。正式入口各阶段均核验作者授权绑定的协议和输入摘要。

目标覆盖不足 8 个包的 TX 均标记。若出现缺类，该方向的完整 22 类 TX 等权准确率和 macro-F1 记为不可用，同时报告实际包等权准确率、逐 TX 覆盖、逐 TX 统计和混淆数据。保留预登记的 22 类，不据此删类。非有限预测计入错误。两方向和三种子配对增益按固定规则报告。

论文应说明 OSU 原数据集包含 25 台设备，按事先设定的双 RX 源域覆盖标准纳入其中 22 台。当前主稿留待正式结果产生后更新。

## 正式入口

以仓库版本中的脚本及原始 IQ 执行。审阅 S49_22TX_PROTOCOL.json 和同目录证据。在确认冻结协议后，执行目录须提供 S49_22TX_AUTHORIZATION.json。字段包括 author、author_confirmed、protocol_sha256 和 scope。scope 的固定值见协议。作者授权应绑定本次交付的协议 SHA-256。未授权时三个命令均会退出。

    D:/crossatten/.venv/Scripts/python.exe research/s49_osu_outdoor/train_22tx.py train --execution D:/crossatten/.execution-s49
    D:/crossatten/.venv/Scripts/python.exe research/s49_osu_outdoor/train_22tx.py seal --execution D:/crossatten/.execution-s49
    D:/crossatten/.venv/Scripts/python.exe research/s49_osu_outdoor/train_22tx.py report --execution D:/crossatten/.execution-s49

重复执行 train 会校验并跳过已完成项，从最近的原子快照恢复未完成项。可用 --job 配合协议中的任务 ID 单独恢复某项。seal 对全部 24 项核验后才写入封存清单。目标报告在相同封存权重上统一检测、评分并保留不利结果。
