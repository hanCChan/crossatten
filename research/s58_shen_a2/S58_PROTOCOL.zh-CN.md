# S58：原Shen TMC2024四阶段HStem的A2配方迁移

作者2026-12-05最新补充明确将“另一套Shen LoRa”指认为TIFS2022 S53，并优先建议将已验证A2带回原Shen TMC2024。按最新指示执行六次原两折/三种子配对训练；此前W0的24格预算×AWGN草案保持未启动。本轮不把OSU跨位置与Shen跨接收机混为一谈。

## 不变项

原四阶段HStem＋两层普通PlainMHA、133,690参数、8192点原始IQ、TrueIB五视图、原Shared CNN与分类头全部保留。Tokenizer Conv MAC=42,467,328，输出32×64 Tokens。初始化保持stable_seed('P-H5x160',fold,seed_label)，标签201/202/203与原A完全对应。

复用S56核验的P-H5x160原缓存与8000训练/2000源验证包，每RX/TX前160训练、后40验证，不抽新样本。折0源b210_1/rtl_1/rtl_3/rtl_6/rtl_9，Dev为b200_mini_1/pluto_1/rtl_2/rtl_5/rtl_7；折1互换。所有角色按折隔离，不把另一折反馈用于当前折选模。Confirm四台与六台受保护RX均不读取。

## 固定A2训练

直接调用S53实际使用的research/s51_physics/train_final.py::train_epoch及physical.py::augmented_views；Channel复用research/s42_lora_baselines/siamese.py。逐文件摘要与S53冻结登记核对，不改CFO范围、相位、信道、分支概率或损失。

每原包生成两个独立增强视图：附加CFO均匀±150Hz、全局相位均匀±π；每视图50%选择原0–50dB AWGN，50%选择原Ma Channel。Channel包含其固有10–40dB噪声，两个分支互斥，不在Channel上再叠加普通AWGN。Channel原实现包含五个分数延迟tap、指数PDP与Jakes型变化，参数保持原代码。

重要实现边界：batch为64个原包，生成128个增强视图，在同一次model forward中计算平均CE；标签repeat(2)。这在损失代数上等于两个视图平均CE，但BN看到的是128视图联合批次，并非两次64视图独立前向。完整保留S53此行为，不将其悄悄改成两个forward；它是整套A2干预的一部分。

AdamW lr0.001、weight_decay0.0005；200完整epoch，无早停；125更新/epoch，每fit25,000更新，六fit总150,000更新。保持S26原零起点update的5轮warmup＋cosine函数。没有EMA、没有fit-only BN重校准、没有一致性损失、没有预训练。

原A与A2的优化器更新数和原包曝光数相同；A2增强视图曝光为两倍（每fit320万，六fit1920万），计算/BN批次行为不完全相同，不能称训练计算完全匹配，也不能将变化归因于单项物理增强。

数值设置沿用S53正式训练：FP32，matmul与cuDNN两项TF32均关闭。原A历史训练允许cuDNN TF32，这一执行差异如实披露。每完整epoch保存模型、优化器、最佳源模型、历史及Python/NumPy/CPU/CUDA/样本顺序RNG；A2视图流按固定训练seed与epoch恢复，不补种子。

## 源选模与统一Dev评价

仅由干净源验证RX等权CE选择最早最小checkpoint，原验证包不增强。所有200轮都完成，不根据Dev取消或延长任务。全部六个权重/config/history/result完整SHA-256封存后才读取相应Dev输入并统一测试。推理为原单包、单次原始IQ前向，无CFO oracle、无TTA。

主比较使用S56已封存原A的同口径FP32双TF32关闭预测（97.333%），保存原97.335% GPU、Native及历史Confirm结果。A2以相同逐包ID、相同最大128包分批方式评价。报告逐折/种子/RX/TX、RX等权准确率/Macro-F1、最差RX、六配对增益、10个RX先平均种子后的条件bootstrap区间（10,000次，seed58058）。Dev已用于历史研究，本轮不能称全新盲测。

即使A2达到或未达到97.335%，都保留全部结果。不能仅凭本轮HStem增强试验宣称相同增强下结构优于FR/LP；若未来要比较结构，必须另行登记共同A2控制。本轮不扩增结构或外部基线，不替换TIFS主稿及已确认插图。

交付源训练历史、全部六模型、逐包预测、完整混淆矩阵、原A配对对照、科研报告、代码摘要与S58_RESULTS.zip。
