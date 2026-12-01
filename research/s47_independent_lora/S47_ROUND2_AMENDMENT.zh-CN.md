# S47 第二轮登记修订（未冻结）

保留原 registration.draft.json 及全部历史记录；新草案为 registration.s46b-amendment.draft.json。尚未训练的辅助 Patch-Lite 替换为 CM-LP-FR，保留 HStem、密集 LP 和完整 CIS 残差编码器的 Shen-CE。总预算仍为 4×2×3=24，不增加第五种模型。

主指标为 TX 等权准确率，主要对比 HStem−CM-LP-FR，HStem−密集 LP 为关键复现对比；同时报告包等权准确率、25类 macro-F1、逐TX/方向/种子及覆盖。仅两台物理 RX，不做 RX 总体 Bootstrap 显著性宣称。

HStem、LP、FR 使用相同冻结物理包和表示访问范围。Shen-CE 拟采用共同带宽的明确适配版本，保持完整 CIS/残差编码器和 25 分类头；不冒充原作者全部 Native 配方。RX2 的源时段检查、跨 RX 绝对事件/时钟界限及最终共同包清单仍需补齐。保留原0–10/10.5–14/15–20秒草案，但不得将其写成绝对跨RX无事件重叠已经证明。

OSU 是独立采集系统上的历史数据复现，不是全新盲测。先完成物理/时间协议及作者冻结，再考虑这24次；本轮正式训练0次。
