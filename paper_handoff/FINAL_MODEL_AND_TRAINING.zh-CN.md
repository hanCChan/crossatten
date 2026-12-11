# 冻结模型、理论和训练

结构来源以 `sources/research/s65_external_audit/evidence/FINAL_HSTEM_ACTUAL_MODEL_METADATA.json` 为准。该元数据针对真实 checkpoint 的三种实例核查，不能使用旧 `FINAL_MODEL_CONFIG.json` 内过时的 WiSig 派生长度。`data/ACTUAL_PARAMETER_SHAPES.csv` 逐项列出三份冻结 CPU state_dict 的参数名称、形状、元素数、BN 缓冲区与 checkpoint SHA-256；参数总数分别核对为 133,690 / 86,586 / 86,326（TMC / ManyRx / ManySig），没有构造网络、进行前向或访问 GPU。

## 实际四阶段

| 实例 | 层 | 核/步长 | 通道 | 长度 | 层参数 | Conv MAC/包 |
|---|---:|---|---|---|---:|---:|
| TMC | 1 | 8/4 | 32→48 | 8192→2048 | 12432 | 25,165,824 |
| TMC | 2 | 8/4 | 48→64 | 2048→512 | 24768 | 12,582,912 |
| TMC | 3 | 8/4 | 64→64 | 512→128 | 32960 | 4,194,304 |
| TMC | 4 | 4/4 | 64→64 | 128→32 | 16448 | 524,288 |
| ManyRx | 1 | 4/2 | 32→48 | 256→128 | 6288 | 786,432 |
| ManyRx | 2 | 4/2 | 48→64 | 128→64 | 12480 | 786,432 |
| ManyRx | 3 | 4/2 | 64→64 | 64→32 | 16576 | 524,288 |
| ManyRx | 4 | 1/1 | 64→64 | 32→32 | 4160 | 131,072 |
| ManySig | 1 | 4/2 | 32→48 | 256→128 | 6288 | 786,432 |
| ManySig | 2 | 4/2 | 48→64 | 128→64 | 12480 | 786,432 |
| ManySig | 3 | 4/2 | 64→64 | 64→32 | 16576 | 524,288 |
| ManySig | 4 | 1/1 | 64→64 | 32→32 | 4160 | 131,072 |

四阶段之后均得到 32×64 tokens。前三级是 Conv1D–BN–GELU，第四级是仿射 Conv1D。共享前端包含保持长度的 7/5 核卷积、32 通道、BN/LeakyReLU。LoRa 前端包含 RMS、固定 TrueIB 重建和 I/Q/标准化 log-FFT 幅度/log 包络/相位五视图；WiSig 固定前端按 `baseline_s55.features` 与 phase-first 适配，不能将 LoRa 的带宽掩模直接套到 Wi-Fi。

后端是两个独立 PlainMHA（宽度 64、4 头），QKV、softmax(QKᵀ/√16)、AV、输出投影、残差及 LayerNorm；并非新增交叉注意力或带有任意 FFN 的完整 Transformer 堆叠。位置编码、预归一化、最终归一化、均值池化及分类器以参数形状表和源代码为准。LoRa/ManyRx 有 10 类，ManySig 有 6 类。MHA 层数和 token 数是保留固定设计，没有完整敏感性搜索。

## 对照与感受野

LoRa HStem/FR 参数分别为 133,690 / 134,190，tokenizer 卷积 MAC 均为 42,467,328。Long-Patch 为 138,346 参数、2,916,352 tokenizer Conv MAC。LP 匹配跨度而不匹配计算量；FR 在全长点混合后才压缩，有真实非线性处理，不应画成纯单层线性投影。WiSig FR 按另一套固定算术匹配，不能说所有波形均同时精确参数匹配。

卷积长度 Nₗ=⌊(Nₗ₋₁+pL+pR−kₗ)/sₗ⌋+1；跳距 Jₗ=sₗJₗ₋₁；名义支持 Rₗ=Rₗ₋₁+(kₗ−1)Jₗ₋₁。LoRa 从共享 CNN 的 R₀=11、J₀=1 开始得到 R=18,46,158,350 和 J=4,16,64,256。LP 的 k=340,s=256,p=42（8 groups）及 pointwise 投影得到同跨度350、中心127.5、相邻重叠94。FR 是相同名义跨度，但工程探针仅有340个非零梯度位置；不应声称与 HStem 完全相同的致密采样支持。

以上是 BN 冻结时五视图卷积路径的名义支持。FFT/RMS 等全局变换、训练态 BN 和后续注意力使其不能被直接称为原始物理 IQ 的完整有效感受野。

## 输入相关局部映射

在相同共享前端输出 u 上，LP 的映射 zLP=Wu+b、ΔzLP=WΔu。推理态 BN 为仿射映射，HStem 的局部 Jacobian 可写为 KH,4 D₃ B₃ KH,3 D₂ B₂ KH,2 D₁ B₁ KH,1；D 是当前输入点 GELU 导数的对角算子。于是 ΔzH≈JH(u)Δu，映射随输入改变。共享 CNN 本身也非线性，因此仿射对照是在共同 H₀ 后定义的，不能说 LP 整网对原始 IQ 线性。该推导说明表达机制差异，不证明接收机不变性、普遍鲁棒性或层次结构必然获胜。

## A2 双视图与选择

AdamW：lr=0.001，weight_decay=0.0005；5轮 warmup 后 cosine，固定200轮；每批64个原始包产生128个独立视图，计算平均 TX 交叉熵，没有额外 consistency loss。选择最早最低干净源验证、RX等权 CE 的 checkpoint。目标集不选 epoch、种子或 BN 统计。

额外 CFO：LoRa ±150 Hz（fs=1 MHz），WiSig ±3,750 Hz（fs=25 MHz）；随机相位 U[−π,π]。以0.5概率选普通 AWGN 0–50 dB 或登记的信道分支及其原生10–40 dB噪声。LoRa 沿用 Ma fractional-delay/Jakes，WiSig 固定三抽头延迟[0,1,3]。共同物理原则不代表两个波形实现逐位一致；CFO包含潜在TX指纹和RX/环境干扰，不应一律视为纯噪声。

A 是单视图 AWGN；A2 是双视图及物理增强。A/A2 的原包曝光/更新预算匹配，但网络视图数和训练计算不同。源选择先冻结统一方案，再复用或完成各数据集验证；OSU S51-C 资产早于统一最终登记，保持其历史环境披露。

## 计量边界

S61 HStem/FR 全模型 counted MAC 包含 Conv/Linear/PlainMHA 算术，LoRa为95,027,840；OSU 统一 Conv/Linear 表为94,765,696，排除了注意力矩阵乘，二者不可直接混用。FFT、归一化、逐元素运算、池化、内存移动均不由该 MAC 完整表示。实测时延另含记录的前端成本；ASKNet 的 QR/Koopman 等未被神经MAC完整统计。
