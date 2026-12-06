# 精简队列与计算预算

快照：2026-12-06T12:24:22+08:00。S60剩余连续训练/验证墙钟估计18.1小时，不含系统睡眠。

| 项目 | 优先级 | 新拟合数 | 可复用权重/结果 | 剩余更新 | 连续小时估计 |
|---|---|---:|---:|---:|---|
| S60-B | MUST_CONTINUE_FROZEN | 9–9 | 0–0 | 201750–201750 | 3.8–5.3 |
| S60-C | MUST_CONTINUE_FROZEN | 18–18 | 0–0 | 450000–450000 | 12.4–17.3 |
| S61 physical/budget4arms | CORE | 24–24 | 0–0 | 600000–600000 | 12.2–16.1 |
| Selected non4-stage + A | CONDITIONAL_CORE | 0–6 | 0–0 | 0–150000 | 0.0–2.7 |
| BN/GELU final-config check | OPTIONAL_AFTER_MAIN | 0–12 | 0–12 | 0–300000 | 0.0–8.1 |
| MHA0/1/3 sensitivity | DEFERRED | 0–0 | 0–0 | 0–0 | 0.0–0.0 |
| Token16/64 sensitivity | DEFERRED | 0–0 | 0–0 | 0–0 | 0.0–0.0 |
| WiSig source-only A2/W0 | CORE | 4–4 | 0–0 | 138200–138200 | 待隔离profile |
| TIFS22 repaired3methods + Fed Wave | CORE | 0–15 | 0–0 | 0–172740 | 待隔离profile |
| External source diagnostics | DIAGNOSTIC_SEPARATE | 0–22 | 0–0 | 0–49840 | 待隔离profile |
| Final core/FR5entries | CORE_REUSE_FIRST | 46–70 | 8–32 | 291000–3179200 | 待隔离profile |
| Qualified historical WiSig baselines | REUSE | 0–0 | 96–96 | 0–0 | 0.0–0.0 |
| Protected confirmation | FINAL_EVALUATION_ONLY | 0–0 | 12–12 | 0–0 | 0.0–0.0 |

主冻结前标准消融从66降为24，减少42次/105万次更新。其中MHA/Token30次明确暂缓；BN/GELU先用历史机制证据，新增精确对照另审。
未有可比较日志的方法以空值/待profile显示；0小时仅表示明确暂缓/复用，或早停条件下尚无可保证的下界。禁止把未知时间加总成准确截止日。
78格最终评价只可能新增46–70次训练，随最终深度和配方决定；不把78全部按新训计费。
表内训练/验证墙钟是连续计算代理，不是CUDA事件测得的纯GPU核小时。源诊断与正式训练分开计数。
S60结束后只生成隔离profile及实际分支预算，审核通过前不自动启动S61。旧登记及结果未覆盖。

## 五条目外部基线覆盖

| 评测条目 | 已通过整组源学习检查的方法数 | 可复用方法 | 需要补齐 |
|---|---:|---|---|
| TMC | 5 | FAN; IB-RFF; Ma; Shen-CE; Shen-DANN | 复用 |
| TIFS22 | 2 | FAN-stage1; IB-RFF-stage2 | Ma; Shen-CE; WaveMLP |
| Federated | 4 | Shen-CE-common-band; Ma-SingleRX; FAN; IB-RFF | WaveMLP-adapted |
| ManyRx | 4 | ASKNet; FAN; IB-RFF; WaveMLP | 复用 |
| ManySig | 4 | ASKNet; FAN; IB-RFF; WaveMLP | 复用 |

当前TIFS22还未达到至少4种强基线的门槛，不能宣称五条目主表已完成。FR为内部对照，不计入外部方法数。
这是五个评测条目、四个数据家族；ManyRx与ManySig来自WiSig且存在重叠，不表述为五个完全独立的数据集。
