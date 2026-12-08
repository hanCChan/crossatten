# 最终冻结方案的五条目比较

源学习资格通过的外部方法数：{'TMC': 5, 'TIFS22': 3, 'Federated': 4, 'ManyRx': 4, 'ManySig': 4}。
FR为内部对照；历史方法保留原生训练和已审计预测，计算环境差异单独披露。种子SD不是独立RX总体区间。

| 条目 | 任务 | 方法 | Accuracy% | Macro-F1% | SD pp | 源资格 |
|---|---|---|---:|---:|---:|---|
| Federated | CR | FR | 78.411 | 77.732 | 1.852 | True |
| Federated | CR | HStem | 88.611 | 88.455 | 1.144 | True |
| ManyRx | CR | FR | 92.971 | 91.196 | 0.225 | True |
| ManyRx | CR | HStem | 92.911 | 91.130 | 0.182 | True |
| ManyRx | CRD | FR | 89.199 | 87.027 | 1.393 | True |
| ManyRx | CRD | HStem | 89.453 | 87.160 | 0.750 | True |
| ManySig | CR | FR | 95.590 | 95.409 | 0.843 | True |
| ManySig | CR | HStem | 95.780 | 95.628 | 1.407 | True |
| ManySig | CRD | FR | 95.016 | 94.773 | 0.580 | True |
| ManySig | CRD | HStem | 94.347 | 94.009 | 1.721 | True |
| TIFS22 | Channel | FR | 87.547 | 87.089 | 7.258 | True |
| TIFS22 | Channel | HStem | 92.103 | 92.007 | 8.555 | True |
| TMC | CR | FR | 97.888 | 97.858 | 0.281 | True |
| TMC | CR | HStem | 98.628 | 98.624 | 0.090 | True |
| TMC | CR | ASKNet | 65.092 | 62.995 | 31.936 | False |
| TMC | CR | FAN | 72.555 | 71.309 | 2.683 | True |
| TMC | CR | IB-RFF | 73.533 | 72.427 | 2.873 | True |
| TMC | CR | Shen-CE | 93.535 | 93.347 | 1.011 | True |
| TMC | CR | Shen-DANN | 94.208 | 94.047 | 1.028 | True |
| TMC | CR | Ma | 95.890 | 95.690 | 1.152 | True |
| ManyRx | CR | ASKNet | 91.187 | 89.225 | 0.120 | True |
| ManyRx | CRD | ASKNet | 88.770 | 86.503 | 0.187 | True |
| ManyRx | CR | FAN | 90.189 | 88.114 | 0.338 | True |
| ManyRx | CRD | FAN | 87.558 | 85.264 | 0.798 | True |
| ManyRx | CR | IB-RFF | 90.216 | 88.122 | 0.276 | True |
| ManyRx | CRD | IB-RFF | 88.070 | 85.859 | 0.882 | True |
| ManyRx | CR | WaveMLP | 90.833 | 88.849 | 0.234 | True |
| ManyRx | CRD | WaveMLP | 88.056 | 85.616 | 0.354 | True |
| ManySig | CR | ASKNet | 94.428 | 94.271 | 0.493 | True |
| ManySig | CRD | ASKNet | 93.484 | 93.150 | 0.112 | True |
| ManySig | CR | FAN | 89.225 | 88.611 | 2.244 | True |
| ManySig | CRD | FAN | 88.271 | 87.756 | 2.557 | True |
| ManySig | CR | IB-RFF | 91.171 | 90.765 | 2.907 | True |
| ManySig | CRD | IB-RFF | 91.093 | 90.819 | 1.685 | True |
| ManySig | CR | WaveMLP | 92.727 | 92.475 | 0.333 | True |
| ManySig | CRD | WaveMLP | 91.037 | 90.409 | 1.146 | True |
| TIFS22 | Channel | FAN | 56.133 | 53.496 | 2.863 | True |
| TIFS22 | Channel | IB-RFF | 59.400 | 57.054 | 2.853 | True |
| Federated | CR | Shen-CE-common-band | 86.272 | 85.588 | 0.673 | True |
| Federated | CR | Ma-SingleRX | 36.544 | 29.926 | 4.483 | True |
| Federated | CR | FAN | 23.856 | 16.786 | 2.731 | True |
| Federated | CR | IB-RFF | 23.889 | 17.059 | 1.777 | True |
| TIFS22 | Channel | Ma-Spec-Siamese | 76.838 | 75.143 | 18.185 | True |
