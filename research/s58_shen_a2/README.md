# S58 original Shen + A2

按作者最新指示优先执行原Shen TMC2024的四级HStem＋A2：两个原Source/Dev折、201/202/203种子，共六次200轮训练。W0的24格草案暂不执行。

原网络、源数据和初始化不变；AdamW0.001/wd0.0005、原包batch64、5轮warmup＋cosine、无EMA/BN重校准。A2逐字节复用S53训练入口与物理增强代码；128增强视图一次联合前向。

协议S58_PROTOCOL.zh-CN.md；登记及进度见evidence/。入口autorun_s58.py自动执行训练、六模型封存、Dev评价、结果核验和打包；每完整epoch支持恢复。完成后报告S58_RESULTS.zh-CN.md，结果包D:/crossatten/outputs/S58_RESULTS.zip。当前TIFS主稿不修改。
