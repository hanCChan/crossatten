# S59-A：Federated LoRa TIFS 2024 数据审计

状态：数据读取及完整性审计完成；可准备带明确条件的 N210↔RTL 双向10类实验。**正式训练未启动，协议草案未授权。**

## 身份与来源

用户提供 `D:/crossatten/tifs_2024_dataset.zip`，15,606,749,601 字节（14.535 GiB）。归档 SHA-256：`4d1d1d77e3a9879be94ea6231dff1de9fa595836c51f27935fd199e71fb6657d`。
这是 *Federated Radio Frequency Fingerprint Identification Powered by Unsupervised Contrastive Learning* 对应语料，区别于 S53 TIFS 2022 和 S58 TMC 2024。
来源：[DataPort，DOI 10.21227/nkdv-az07](https://ieee-dataport.org/documents/lorafederatedrffidataset)、[官方代码固定版本](https://github.com/gxhen/federatedRFFI/tree/de6b73fa9624899d6a7dd6d60c232e6028da5815)、[原论文](https://www.eng.auburn.edu/~szm0001/papers/tifs24.pdf)。
不能将其称为另一独立采集团队的数据；与既有 Shen 语料是否复用物理板卡，缺少跨论文序列号记录，尚未证明。
官方声明数据和代码采用 CC BY-NC-SA 4.0；本交付包不含原始 IQ 或原论文 PDF。

## 真实覆盖

论文 Table I 给出60个 TX 的分组、6台不同型号 RX；本地文件的逐类数量与其分组规模相符。前4个客户端覆盖互不相同的50台 TX；N210 与 RTL 共享另外10台：LoPy4 21–25、Dragino 1–5。
N210 A/B/C/D 是同一 RX 的4个位置记录，不能计作4台独立接收机。全体6台 RX 的共同 TX 交集为空；只有 N210–RTL 具有10类闭集交集。

| 文件 | 包数 | 标签数 | 每标签包数 |
|---|---:|---:|---:|
| test/b200_mini_test.h5 | 5,000 | 10 | 500 |
| test/b200_test.h5 | 7,500 | 15 | 500 |
| test/b210_test.h5 | 10,000 | 20 | 500 |
| test/n210_A_test.h5 | 5,000 | 10 | 500 |
| test/n210_B_test.h5 | 5,000 | 10 | 500 |
| test/n210_C_test.h5 | 5,000 | 10 | 500 |
| test/n210_D_test.h5 | 5,000 | 10 | 500 |
| test/pluto_test.h5 | 2,500 | 5 | 500 |
| test/rtl_test.h5 | 5,000 | 10 | 500 |
| train/client_1_train.h5 | 7,500 | 5 | 1500 |
| train/client_2_train.h5 | 15,000 | 10 | 1500 |
| train/client_3_train.h5 | 22,500 | 15 | 1500 |
| train/client_4_train.h5 | 30,000 | 20 | 1500 |

合计 125,000 包：官方 train 目录75,000包、test 目录50,000包。每包8192个复数采样，float64 的 I 块后接 Q 块。
`TX_RX_COVERAGE.csv` 按论文设备清单与实际均衡计数生成；`evidence/FILE_LABEL_COVERAGE.csv` 保存不作身份推断的原始标签计数。
不同客户端相同的数值标签不能直接合并成同一个物理 TX。Table I 确定设备组，但 HDF5 未给出序列号或逐标签物理身份交叉表；两台目标 RX 的相同标签及共同设备组为配对依据，仍需保留其来源层级。

## 审计结论与边界

1. 所有13个成员 CRC、长度校验通过；IQ 全量扫描无 NaN/Inf、全零包或完全重复包。与已有44,000包冻结证据比较无完全重复，详见完整性报告。
2. 1024点强周期和约0.125 cycles/sample 频带支持存储端约1 MHz；官方加载器默认抽取2倍，对应4096复点、论文500 kHz，不能再盲目重采样。
3. 该发布物是已截取的前导 IQ，论文描述包括同步与频偏补偿。保存的 CFO 字段不能当成当前 IQ 上应再次消除的残差；不得重复补偿。
4. 可以规划双向跨硬件识别，无法实现附件设想的源 RX／独立开发 RX／测试 RX 三路互斥。草案改用源 RX 验证并明确降低外部验证口径。
5. HDF5 没有事件 ID、时间戳、会话边界或原始连续捕获数据。无完全重复不等于证明不同物理发射事件；不得声称严格事件隔离或接收机硬件因果分离。
6. 没有加载模型、输出目标准确率、启动训练或改动主稿；未读取旧 TMC Confirm 或6台受保护 RX 的 IQ。S58 冻结结果保持原样。

下一步是审阅 `SPLIT_PROTOCOL.md`，完成必要的标签／事件来源说明和外部基线适用性核验，再登记正式训练；当前不扩大模型搜索。
