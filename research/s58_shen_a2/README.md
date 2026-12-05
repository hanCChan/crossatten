# S58 original Shen + A2

已于2026-12-05 13:50完成全部六次200轮训练、封存和统一Dev测试。A2平均98.628%，原A同精度复评97.333%，增益1.295pp，六组与十台RX均值全正。完整结果见S58_RESULTS.zh-CN.md；逐RX/TX与完成复核见audit/S58_COMPLETION_REVIEW.zh-CN.md。最差RX提高至96.050%，但TX39召回略降，全部结果保留。

按作者最新指示优先执行原Shen TMC2024的四级HStem＋A2：两个原Source/Dev折、201/202/203种子，共六次200轮训练。W0的24格草案暂不执行。

原网络、源数据和初始化不变；AdamW0.001/wd0.0005、原包batch64、5轮warmup＋cosine、无EMA/BN重校准。A2逐字节复用S53训练入口与物理增强代码；128增强视图一次联合前向。

协议S58_PROTOCOL.zh-CN.md；登记及进度见evidence/。入口autorun_s58.py自动执行训练、六模型封存、Dev评价、结果核验和打包；每完整epoch支持恢复。完成后报告S58_RESULTS.zh-CN.md，结果包D:/crossatten/outputs/S58_RESULTS.zip。当前TIFS主稿不修改。

当前实验已结束，查阅现有封存结果即可，不重启入口覆盖预测。原始包保留；D:/crossatten/outputs/S58_RESULTS_REVIEWED.zip包含全部原结果及完成状态、逐RX/TX对照和复核说明，附SHA-256清单。
