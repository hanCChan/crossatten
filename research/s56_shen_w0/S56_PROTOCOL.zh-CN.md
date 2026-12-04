# S56：原始Shen HStem的W0训练配方迁移

作者于2026-12-05明确要求参照附件训练执行。本轮回到Shen TMC2024原始四阶段HStem＋PlainMHA，先完成六次B组W0训练。A组复用已冻结六组权重，不重训；不额外加入AWGN C组或单项消融。

## 原结构与输入

采用原13-mixer-cfo-mechanisms/models.py的A1_mha构造，不替换网络。8192点原IQ，经原RMS/TrueIB与五视图前端、Shared CNN、32→48→64→64→64四阶段Tokenizer、32×64 Tokens、两层普通PlainMHA及原分类头，共133,690参数。前三层kernel8/stride4/padding2＋BN/GELU，最后kernel4/stride4仿射卷积。Tokenizer Conv MAC为42,467,328。原初始化由stable_seed('P-H5x160',fold,seed)恢复，公共参数哈希与六组历史配置核对。

附件所写WiSig“2256点”为文字错误，S55真实输入为256点；本轮完全不迁移WiSig输入、三阶段卷积或分类头。

## 原数据与隔离

复用P-H5x160缓存和configs/protocol.json：TX31–40，原200包/TX/RX随机抽样固定，每类按原始行序前160训练、后40源验证。每折5个源RX，8000训练包、2000源验证包。

折0源：b210_1、rtl_1、rtl_3、rtl_6、rtl_9；Dev：b200_mini_1、pluto_1、rtl_2、rtl_5、rtl_7。折1角色交换。种子201、202、203，每折三次，从原随机初态训练。各折独立源域权限，另一折的源角色不允许反向给当前折提供评价反馈。

仅合法源缓存用于数据/索引摘要核验；所有输入x、标签y、原始rows与S26冻结摘要一致，连续标签0–9及物理TX31–40保留。六组B全部封存后，才读取相应Dev用于模型评价。Confirm四台和六台受保护RX不读取。原始采集文件不重新选包，不改划分，不使用CFO/SNR元数据作为模型输入。

## B组冻结配方与预算

迁移S55 W0：Adam lr0.001、weight_decay0.001、batch128、40个完整epoch，无早停、无AWGN或其他增强；每轮覆盖8000包，63次更新（末批64），每fit2520次，总15,120次。每步EMA0.999，use_buffers=False；每轮部署副本仅用8000源训练包通过原update_bn内核重校准。保留学生与EMA状态，不用源验证或Dev校准BN。

ReduceLROnPlateau由raw学生的干净源验证RX等权CE驱动，factor0.1、patience5、minlr1e-6。用校准后EMA的干净源验证RX等权CE选择最早最小值。调度与选模的分工与S55一致。

全程FP32，matmul与cuDNN两项TF32均关闭。保存每完整epoch的学生、EMA、优化器、调度器、最佳部署状态、历史及Python/NumPy/CPU/CUDA/样本顺序随机状态，完整恢复，不补跑新种子。

**本轮不是等训练预算A/B。** 历史A为AdamW lr0.001/wd0.0005、batch64、200轮、AWGN0–50dB、5轮warmup＋cosine，每fit25,000更新；B每fit2520更新，仅A的10.08%，样本epoch数为20%。EMA与BN重新前向有额外开销，报告训练墙钟与完整历史，不能仅按更新数宣称相同比例的总算力节省。

## A/B统一评价与记录

六组B权重、配置、40轮历史及任务记录SHA-256封存后，才对历史A与B在同一Dev缓存、batch128和同一FP32双TF32关闭口径下统一评价。历史A权重直接使用，不修改BN或其他参数。A训练的历史cuDNN TF32允许状态如实披露，不能声称训练数值模式完全相同。

保留97.335% GPU、97.333% Native与历史Confirm96.508%原记录。本轮统一A复评单列，不覆盖旧数值；报告逐折/种子/RX/TX、RX等权准确率与Macro-F1、最差RX、种子波动及B−A配对差。先平均每RX三种子，再以10个RX重采样10,000次、seed56026，给出条件区间，不把包或种子作为独立RX。

所有正面、负面和混合结果完整保留。B与A差异是整套配方及训练预算差异，不能单独归因于EMA、BN、AWGN或优化器。Dev不用于选择本轮B配方；不能据结果静默修改它。后续C组需另行明确登记，本轮不自动新增。

交付训练入口、数据/协议/代码摘要、权重、日志、逐包预测、中文报告与S56_RESULTS.zip。当前TIFS主稿保持原版本。
