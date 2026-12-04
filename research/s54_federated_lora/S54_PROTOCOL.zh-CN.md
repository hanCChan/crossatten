# S54 Federated LoRa：数据可行性审查

作者确认继续S54–S55实验扩展，WiSig优先；S54数据由作者下载后提供。本轮尚未下载新的大文件，也未开展S54正式训练。

## 已有数据与新增数据的区别

现有Shen TMC2024多接收机数据用于主实验；`D:/crossatten/LoRa_RFFI.zip`为Shen TIFS2022，已用于S53。新增S54是Shen等2024年的Federated RFFI语料，官方归档名 `tifs_2024_dataset.zip`，页面标示14.53GB，DOI `10.21227/nkdv-az07`。三者不能因为作者或数据集简称相同而互换。

官方入口：[DataPort](https://ieee-dataport.org/documents/lorafederatedrffidataset)、[federatedRFFI](https://github.com/gxhen/federatedRFFI)、[论文](https://www.eng.auburn.edu/~szm0001/papers/tifs24.pdf)，论文DOI `10.1109/TIFS.2024.3469820`。当前代码版本为 `de6b73fa9624899d6a7dd6d60c232e6028da5815`。

D盘文件名与候选ZIP成员审查见 `evidence/S54_LOCAL_SEARCH.json`；未发现指定归档或client5/6文件。扫描仅涉及文件名和归档成员表，没有打开受保护Shen IQ。旧TMC数据的rtl_1等文件不作为本数据集替代。

## 下载后准入与输入

首先核验client5 N210与client6 RTL-SDR是否确实共享Table I的LoPy4 21–25及Dragino1–5，必须有物理设备与标签映射依据。记录原始文件长度、SHA-256、HDF5键、I/Q排列、记录与事件身份、采样率、前导长度、同步/CFO状态和逐类覆盖。无可靠身份依据或覆盖不足时不启动正式训练。

论文配置为500kHz/BW125kHz/SF7，但原作者 `LoadDataset` 默认还会每两点抽取一次；实际存储采样率和长度必须核实，不能把加载器抽样后的速率无条件当作原文件速率。仅在确定4096复点对应500kHz的情况下，使用固定带限2倍重采样得到8192点/1MHz；若原文件已经是8192点/1MHz，则不重复插值。所有内部控制使用相同真实信息及输入口径。

## 正式预案

四模型HStem、CM-LP-FR、Long-Patch、Ma Spec+Siamese，双向N210→RTL及RTL→N210，各三种子，共24次。内部三结构继承A2和共同后端/预算，Ma使用已审计单源实现；不引入联邦训练或预训练。

360源训练/40验证/200目标包每TX为优先预案，实际按独立文件/事件和共同覆盖冻结，不能强行复制包补数。例如若原始独立fine-tuning/test记录仅200/300，则优先保留原记录角色，另登记160/40源划分及300目标；该选择只依据覆盖与记录结构，不读取模型目标准确率。

双方向按各自角色隔离，优先事件/记录隔离，无元数据时据实说明包级边界；发现源目标重复或无法证明物理设备对应则停止相应实验。原始数据保留，不选类、不补种子、不基于目标调参。所有模型封存后统一目标评价。六台受保护Shen TMC2024 RX不访问，TIFS主稿不修改。
