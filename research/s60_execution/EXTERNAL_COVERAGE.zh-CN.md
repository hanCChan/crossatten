# 五个评测条目的外部基线覆盖

已在五个评测条目完成HStem实验，但不是五份完全独立的数据来源：WiSig ManyRx/ManySig共享信号。不能把内部FR/Long-Patch算作外部强基线。

| 评测条目 | 已完成外部配置数 | 已有方法 | 待补 |
|---|---:|---|---|
| Shen TMC 2024 | 6 | Ma Spec+Siamese;Shen-CE;Shen-DANN;FAN;IB-RFF;ASKNet | — |
| Shen TIFS 2022 | 5 | Ma Spec+Siamese;Shen-CIS-CE;FAN;IB-RFF;WaveMLP-adapted | — |
| WiSig ManyRx | 4 | ASKNet;FAN;IB-RFF;WaveMLP | — |
| WiSig ManySig | 4 | ASKNet;FAN;IB-RFF;WaveMLP | — |
| Federated TIFS 2024 | 4 | Shen-CE-common-band;Ma-SingleRX;FAN;IB-RFF | — |

Shen TMC的CE/DANN来自同一论文，六配置对应五种方法家族；另有Gul联邦试验记录，未计入这里的强基线数。
S53虽完成五种外部方法，但Ma/Shen/WaveMLP部分种子源训练不成功，不能宣称成功复现并全面击败SOTA。
WiSig四种为已审计历史同任务参考；源划分种子、训练配方、数值环境与S55内部控制不完全相同，不作逐种子配对或纯结构贡献。
Federated当前S59只有一种外部适配；S60-A新增18阶段并封存评价后才可改计四种。
五条目都出现HStem/FR结果，并不意味着已经在五条目都完成统一A2和全部外部方法的同条件重训。
