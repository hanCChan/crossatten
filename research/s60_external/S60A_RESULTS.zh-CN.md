# S60-A 正式结果

18个新增阶段封存后统一评价；与冻结S59四模型并列，外部方法共四种。

| 方向 | 方法 | Accuracy% | 种子SD pp | Macro-F1% |
|---|---|---:|---:|---:|
| N210_to_RTL | HStem-MHA | 88.444 | 0.999 | 88.174 |
| N210_to_RTL | CM-LP-FR-MHA | 79.144 | 3.071 | 78.207 |
| N210_to_RTL | Long-Patch-MHA | 76.756 | 1.440 | 75.467 |
| N210_to_RTL | Shen-CE-common-band | 85.211 | 1.426 | 84.109 |
| N210_to_RTL | Ma-SingleRX | 63.089 | 8.965 | 58.034 |
| N210_to_RTL | FAN | 37.711 | 5.461 | 31.754 |
| N210_to_RTL | IB-RFF | 37.778 | 3.554 | 32.301 |
| RTL_to_N210 | HStem-MHA | 88.778 | 2.404 | 88.736 |
| RTL_to_N210 | CM-LP-FR-MHA | 77.678 | 1.406 | 77.256 |
| RTL_to_N210 | Long-Patch-MHA | 80.933 | 3.051 | 80.878 |
| RTL_to_N210 | Shen-CE-common-band | 87.333 | 0.379 | 87.067 |
| RTL_to_N210 | Ma-SingleRX | 10.000 | 0.000 | 1.818 |
| RTL_to_N210 | FAN | 10.000 | 0.000 | 1.818 |
| RTL_to_N210 | IB-RFF | 10.000 | 0.000 | 1.818 |
| both_directions_equal | HStem-MHA | 88.611 | 1.144 | 88.455 |
| both_directions_equal | CM-LP-FR-MHA | 78.411 | 1.852 | 77.732 |
| both_directions_equal | Long-Patch-MHA | 78.844 | 2.244 | 78.172 |
| both_directions_equal | Shen-CE-common-band | 86.272 | 0.673 | 85.588 |
| both_directions_equal | Ma-SingleRX | 36.544 | 4.483 | 29.926 |
| both_directions_equal | FAN | 23.856 | 2.731 | 16.786 |
| both_directions_equal | IB-RFF | 23.889 | 1.777 | 17.059 |

完整方法比较：Ma为SingleRX适配，FAN/IB为LoRa输入适配，Shen-CE沿用S59共同带宽/A2适配。
所有失败或源坍塌阶段保留，不能将其低分解释为成功复现的原方法上限。IB累计成本包括FAN。
三种子和两台已公开目标RX仅支持条件性描述，不是新RX总体显著性或新盲测。S58/S59和主稿保持冻结。
