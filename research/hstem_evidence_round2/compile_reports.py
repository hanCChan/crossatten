"""Compile second-round research reports from measured engineering artifacts."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
P45=ROOT/'research/s45b_physics_protocol';P46=ROOT/'research/s46b_compute_matched_fr';P48=ROOT/'research/s48_feature_stability'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,s):Path(p).write_text(s,encoding='utf-8',newline='\n')
def js(p,x):write(p,json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    syn=read(P45/'S45B_SYNTHETIC_GATE.json');source=read(P45/'S45B_SOURCE_GATE.json');fraction=read(P45/'FRACTIONAL_TIMING_GATE.json')
    eng=read(P46/'S46B_ENGINEERING_GATE.json');process=read(P46/'S46B_PROCESS_RESUME_GATE.json');compat=read(P46/'S47_FR_COMPATIBILITY_GATE.json')
    s48=read(P48/'S48_SYNTHETIC_GATE.json');first=eng['checks'][0]
    rows='\n'.join(f"| {r['snr_db']} | {r['accepted']}/{r['cases']} | {r['all_case_cfo_mae_hz']:.3f} | {r['all_case_timing_mae_samples']:.4f} |" for r in syn['summaries'])
    write(P45/'S45B_PHYSICAL_PROTOCOL_AUDIT.zh-CN.md',f'''# S45-B 物理协议验证与可冻结处理草案

日期：2026-12-01。正式训练 0 次，科研分类器推断 0 次。本报告加强数据表示的可解释性，保留原有方法；没有建立新的同步算法作为 HStem 贡献。

## 已完成的物理证据

`SYNTHETIC_CASES.csv` 完整保留 {syn['cases']} 组已知真值测试：7 个 CFO × 5 个 Timing × 6 个噪声条件 × 3 次。CFO 跨过多个 976.5625 Hz 模糊周期，延迟是有限整帧位移；帧包含 8 个上啁啾、2 个循环移位同步符号、2.25 个下啁啾。该简化信号未实现完整编码、CRC、SFO、多径或碰撞。

估计使用共同时间参考的上下啁啾频率取得粗 CFO，再由 chirp-lag 相位选择整数模糊支路。对本信号约定，f_up≈CFO−Bτ/L、f_down≈CFO+Bτ/L。合成信号结果验证了这里的符号与单位，不直接外推到未知真实包格式。

预先采用 SNR≥20 dB、覆盖率 100%、最大 CFO 误差≤30 Hz、Timing 误差≤0.5 sample 的工程门槛；实测全部通过，最大误差 {syn['high_snr_observed']['max_cfo_error_hz']:.4f} Hz 和 {syn['high_snr_observed']['max_timing_error_samples']:.4f} sample。附加的 30 个无噪分数采样延迟用例全部通过，最大误差 {fraction['maximum_cfo_error_hz']:.4f} Hz / {fraction['maximum_timing_error_samples']:.4f} sample。

| SNR (dB) | 质量门槛接受/总数 | 所有用例 CFO MAE (Hz) | 所有用例 Timing MAE (sample) |
|---|---:|---:|---:|
{rows}

0/−10 dB 的 210 个用例全部未过保守的波形质量门槛，仍完整报告估计误差；这不是低 SNR 通用解调器的性能结论。8 个非匹配 BW/SF 合成格式被固定 125 kHz/SF7 检查拒绝，匹配格式通过。该小网格不等于穷尽检测器误报/漏报。

## 真实源域的有限验证

本轮只读取 RX1、TX1–25、0–10 s 内每 TX 前三个历史检测：{source['source_windows']} 个完整上下文，含每侧 128 点 guard 和后续 14 chirp。共 {source['complex_samples_decoded']:,} 个复采样点、{source['source_bytes_read']:,} 字节；RX2 IQ、目标 IQ、HDF、真实模型权重及分类器推断均为 0。访问规则先写入 access_policy.json；逐次读取范围/窗口摘要见 s45b_source_v1_ACCESS.jsonl。

{source['diagnostic_consistency_pass']}/{source['source_windows']} 个窗口通过上下啁啾形状及模糊支路自洽检查。联合估计总 CFO 范围为 [{source['joint_cfo_range_hz'][0]:.2f},{source['joint_cfo_range_hz'][1]:.2f}] Hz，时间残差为 [{source['timing_estimate_range_samples'][0]:.3f},{source['timing_estimate_range_samples'][1]:.3f}] samples。上下啁啾粗估计与 lag 主值的模周期一致性误差中位数 {source['modulo_consistency_hz']['median']:.3f} Hz、最大 {source['modulo_consistency_hz']['maximum']:.3f} Hz。

这是选中历史窗口的内部一致性，既没有真实 CFO 校准真值，也受原检测器筛选影响。它支持现有名义 chirp 配置在这些源窗口上相容，不能变成全体包检测召回率或“CFO 已解释低准确率”。

TrueIB 在这些窗口的能量保留为 {100*source['trueib_energy_fraction']['minimum']:.3f}%–{100*source['trueib_energy_fraction']['maximum']:.3f}%，中位数 {100*source['trueib_energy_fraction']['median']:.3f}%。未见明显大范围带宽误套的迹象。少量能量也可能承载 TX 信息，因此不把能量百分比直接等同于指纹信息保留率。

## 不增加全量 CFO 校正

总 CFO 包含 TX 与 RX 振荡器贡献。在一个合成的 500 Hz TX 相关频率差示例中，oracle 全量补偿使两波形的归一化距离从 {syn['tx_frequency_removal_example']['normalized_waveform_distance_before']:.3f} 降到 {syn['tx_frequency_removal_example']['after_oracle_total_cfo_compensation']:.2e}。它证明该处理能删除这条人为已知的 TX 频率线索，不证明真实分类器依赖程度。

因此继续使用既有 RMS→名义 TrueIB→视图流程，不新增 CFO 校正模块。联合 CFO/STO 仅作源域诊断；不使用目标准确率、目标标签或目标总体统计选校正。若未来研究残差校正，需另行提出可检验问题，而不是默认全量去除有利。

## 包与事件检查

EVENT_SPLIT_AUDIT.json 对全部 50 个历史清单复算了完整 8192 点 crop 的 [0,10]、[10.5,14]、[15,20] s 内包含关系及 0.5 s guard，全部与旧计数一致。没有重跑目标检测或重选包。

两 RX 的源时段检测序列可找到小残差的相对时差，但近似周期性发包允许多个整包序号偏移。日期/元数据描述以及微秒级对齐残差都不能独立确定绝对事件 ID；不能仅凭这些量证明跨 RX 无同事件跨块重叠。优先查 acquisition 时间戳、发射序号或已有独立采集日志，不把重新训练模型当作解决办法。

实际发射包总数的 ground truth 仍未取得，检测清单只给检出数和候选拒绝数。TX16/18/21 的高检测数保留为样本量/业务节奏差异观察；不因此排除类别。

## GO / MODIFY / STOP

- GO：当前有限源域物理诊断与合成测试可作为协议依据；保留原处理流程与完整日志。
- MODIFY：S47 冻结前补齐 RX2 允许源时段的同口径检查、跨 RX 事件/时钟界限及共同带宽的 Shen-CE 适配说明。当前不触发 24 次训练。
- STOP：不将 149.5 Hz 主值或新估计的总 CFO 直接作为分类前全量校正；不从能量保留或自洽性推导分类收益。

与 [Xhonneux 等的同步研究](https://arxiv.org/abs/1912.11344) 一致，CFO/STO 需联合考虑；[Tapparel 与 Burg](https://arxiv.org/abs/2502.08485) 还讨论了 SFO 对估计的影响。本轮只实现有限诊断，不声称复现两文完整接收机或其低 SNR 能力。
''')
    write(P46/'S46B_COMPUTE_MATCHED_DESIGN.zh-CN.md',f'''# S46-B：CM-LP-FR 唯一候选及六次训练登记草案

日期：2026-12-01。原 S46 设计、审计与冻结结果全部保留。本轮未使用任何目标准确率选择结构，唯一新增架构为双长核分支 CM-LP-FR。

## 实际实现与独立核算

共享 CNN 后先执行 32→76 的 pointwise Conv、BN、GELU，再执行 76→32 pointwise Conv。输入两端各 pad 42，然后两个 groups=8 的 32→64、kernel=160、stride=256 分支相加；左分支使用偏置，右分支无偏置，使每个输出只有一组 64 维偏置。右分支在 padded 输入上偏移 180。没有 56→64 末层。

长核位置是 [0,159]∪[180,339]，共 320 个可学习位置。这个位置定义是在读任何新目标结果前确定的，不是结构搜索结果。

| 指标 | HStem | 原 CM-LP | CM-LP-FR 实测 |
|---|---:|---:|---:|
| 全模型参数 | 133690 | 132070 | {first['whole_model_parameters']} |
| Tokenizer 参数 | 86608 | 84988 | {first['tokenizer_parameters']} |
| Tokenizer Conv MAC | 42467328 | 42397696 | {first['tokenizer_conv_macs']} |
| 对 HStem 参数差 | — | −1.212% | +{first['parameter_difference_pct']:.4f}% |
| 输出 | 32×64 | 32×64 | 32×64 |
| 名义跨度/步长/首中心 | 350/256/127.5 | 同左 | 同左 |
| 强制 56 维末层瓶颈 | 无 | 有 | 无 |

新候选四个 Conv 的实际 forward-hook MAC 分别为 19,922,944、19,922,944、1,310,720、1,310,720，总计恰好匹配 HStem。分支相加、BN/GELU、FFT、内存流量和运行时延不在 Conv MAC 中；不写为总 FLOPs 或实测延迟相同。

## 已测到的秩与真实梯度覆盖

六组初始化的稀疏长核矩阵形状为 64×10880，秩全部为 64；两个模型在相同 128 个合成 token 样本上的中心化特征秩均为 64。这解除原末层的强制 56 维瓶颈，不保证正式训练后特征满秩，也不等于全部表示容量相同。

第二个 token 的共享 CNN 输出梯度支持为 [214,373]∪[394,553]，320/340 个位置。经过共享 CNN 后是 [209,378]∪[389,558]，340/350 个位置；HStem 对应 [209,558]，350 个位置。因此仍有 10 个位置的中间空隙。名义跨度相同不等于密集覆盖相同。

原密集 Long-Patch 保留为主要结构对照，CM-LP-FR 增加同 Conv 预算下的互补证据。新增候选的 grouping、分支求和、输出混合位置、通道宽度和 BN/GELU 数量仍不同，不能单独唯一识别“分层压缩的因果贡献”。这些不是否定已有收益，而是明确这项新增实验究竟回答什么。

## 工程 Gate

fold0/1 × seed201/202/203 的共享前后端初始化与 archived pairing.json 全部一致；同种子重建一致。实际前向 2×2×8192→2×10，全部参数梯度有限。source/validation 角色、接收机与实际文件名、160/40 划分的权限检查在 opener 前拒绝越界，没有打开真实训练或保留文件。

六组均完成磁盘 checkpoint 的模型/BN、AdamW、CPU/CUDA、Python/NumPy、数据顺序和噪声 RNG 恢复，第二步 loss、logits、权重与 optimizer state 逐位一致。另对 fold0/seed201 完成**新的 Python 进程**加载 checkpoint 后的相同核验，亦全部逐位一致。没有测试操作系统崩溃/断电或任意硬件间位级复现。所有 optimizer 更新均使用随机合成张量，正式模型训练次数仍为 0。

25 分类的新增候选也通过 2×2×8192→2×25 前反向检查，参数量 {compat['parameters']}；其公共前后端及新分类头初始化与 HStem 一致。

## 修订后的唯一六次训练草案

拟用 CM-LP-FR **替换尚未训练的旧 CM-LP 草案**，不增加新正式 fit；旧候选设计及记录保留。依旧 2 折×201/202/203，共 6 次、最多 150000 updates。原 HStem/LP 冻结成绩与权重不覆盖、不重训。

训练配方继承 S26：8000/2000 源训练/验证，batch64、125 updates/epoch、固定200 epochs，AdamW lr1e−3、全参数 decay5e−4，5 epochs warmup/cosine；原始 IQ 的 AWGN 0–50 dB 在 RMS/TrueIB 前；minimum clean source RX-equal CE 选择 checkpoint，不按目标分数选择。FP32、AMP off、matmul TF32 off、cuDNN TF32 on，与既有训练一致。

保持同 source 包、order/noise streams 和公共初始化；仅 tokenizer 使用 stable_seed('S46B-CM-LP-FR',data_seed) 的私有初始化。全部六个 checkpoint/source histories/代码和数据清单封存后，统一执行目标分析。

主要比较 HStem−CM-LP-FR；HStem−密集 LP 为现有锚点。此前建议的均值≥0.5 pp、两折均正、至少5/6正、条件 RX CI 下界>0 保留为**待作者确认**门槛；0.5 pp 不是通用显著性定律，条件区间不代表新 RX 总体。报告所有六组、macro-F1、最差 RX、预算与实际成本，不补种子或更换候选救结果。

建议：**GO，进入唯一候选/登记的作者冻结审阅**；不构成本轮正式训练授权。新增预算对照无论领先、追平或反超都保留。若追平，已有 HStem 对直接 LP 的收益并未消失；新的结论会转向“高分辨率通道处理与渐进聚合的计算分配”这条更具体的规律。
''')
    old=ROOT/'research/s46_compute_matched/registration.draft.json'
    s46=dict(status='DRAFT_NOT_AUTHORIZED',client_date='2026-12-01',author_confirmed=False,stage='S46-C proposed after S46-B',
        supersedes_untrained_candidate=dict(path=str(old.relative_to(ROOT)).replace('\\','/'),sha256=sha(old),history_preserved=True),
        candidate='CM-LP-FR',unique_new_architectures=1,model_code='research/s46b_compute_matched_fr/cm_lp_fr.py',
        model_code_sha256=sha(P46/'cm_lp_fr.py'),engineering_gate_pass=True,fresh_process_cuda_resume_pass=process['status']=='PASS',
        nominal_support=350,active_cnn_input_positions=340,omitted_cnn_input_positions=10,
        folds=[0,1],seed_labels=[201,202,203],max_new_fits=6,max_updates=150000,
        primary_contrast='HStem minus CM-LP-FR',historical_dense_lp_anchor_retained=True,
        proposed_thresholds=read(old)['proposed_thresholds'],threshold_author_confirmation_pending=True,
        decision='GO_FOR_AUTHOR_PROTOCOL_FREEZE_ONLY',formal_training_authorized=False)
    js(P46/'registration.s46c.draft.json',s46)
    s47_old=ROOT/'research/s47_independent_lora/registration.draft.json'
    s47=read(s47_old);s47.update(revision='S46B amendment before any formal fit',client_date='2026-12-01',
        prior_registration_sha256=sha(s47_old),prior_registration_preserved=True,
        models=['HStem-MHA','Long-Patch-MHA','CM-LP-FR','Shen-CE-common-band'],
        replaced_auxiliary_control='Patch-Lite-MHA',primary_contrast='HStem minus CM-LP-FR',secondary_contrast='HStem minus dense Long-Patch',
        candidate_25_class_gate_pass=True,physical_gate_pass=False,physical_protocol_frozen=False,
        target_free_clock_event_gate_pass=False,author_confirmed=False,formal_training_authorized=False,
        preprocessing_proposal='Same frozen physical packet extraction and nominal common-band access; no CFO correction. Shen-CE is a common-band adaptation, not an unmodified Native recipe.',
        max_new_fits=24,decision='MODIFY_DATA_PROTOCOL_BEFORE_FREEZE')
    js(ROOT/'research/s47_independent_lora/registration.s46b-amendment.draft.json',s47)
    write(ROOT/'research/s47_independent_lora/S47_ROUND2_AMENDMENT.zh-CN.md','''# S47 第二轮登记修订（未冻结）

保留原 registration.draft.json 及全部历史记录；新草案为 registration.s46b-amendment.draft.json。尚未训练的辅助 Patch-Lite 替换为 CM-LP-FR，保留 HStem、密集 LP 和完整 CIS 残差编码器的 Shen-CE。总预算仍为 4×2×3=24，不增加第五种模型。

主指标为 TX 等权准确率，主要对比 HStem−CM-LP-FR，HStem−密集 LP 为关键复现对比；同时报告包等权准确率、25类 macro-F1、逐TX/方向/种子及覆盖。仅两台物理 RX，不做 RX 总体 Bootstrap 显著性宣称。

HStem、LP、FR 使用相同冻结物理包和表示访问范围。Shen-CE 拟采用共同带宽的明确适配版本，保持完整 CIS/残差编码器和 25 分类头；不冒充原作者全部 Native 配方。RX2 的源时段检查、跨 RX 绝对事件/时钟界限及最终共同包清单仍需补齐。保留原0–10/10.5–14/15–20秒草案，但不得将其写成绝对跨RX无事件重叠已经证明。

OSU 是独立采集系统上的历史数据复现，不是全新盲测。先完成物理/时间协议及作者冻结，再考虑这24次；本轮正式训练0次。
''')
    config=dict(status='DESIGN_ONLY_NOT_EXECUTED',client_date='2026-12-01',author_confirmed=False,formal_fits=0,
        real_model_diagnostics_executed=False,models=['HStem-MHA','Long-Patch-MHA','CM-LP-FR after S46-C'],
        source_fold_ids=[0,1],seed_labels=[201,202,203],packet_selection='first5 packet IDs of each original last40 source-validation TX/RX cell',
        packets_per_fold_per_seed=250,common_interfaces=['tokens32x64','preMHA32x64','prepool32x64','pooled64'],
        internal_hstem_layers='within-model exploratory only',phase='source research design; no independent confirmation claim',
        primary_families=['CFO','timing with same-content control'],
        cfo_hz=[0,-100,100,-500,500,-1000,1000,-4000,4000],timing_samples=[0,-1,1,-4,4,-9,9],
        phase_radians=[0,-.39269908169872414,.39269908169872414,-.7853981633974483,.7853981633974483,-1.5707963267948966,1.5707963267948966],
        iq_image_ratios=[0,.03,.06,.10],fir_echo_ratios=[0,.1,.2],fir_delay_samples=8,
        metrics=['D','B_clean','B_perturbed','R=D/B_clean','W_clean','W_perturbed','effective_rank','feature_norm','accuracy_drop_pp','macroF1_drop_pp'],
        feature_basis='Within each model/layer; no independent PCA coordinate-distance comparison',
        transform_location='raw IQ before complete frozen model preprocessing',
        real_run_prerequisites=['Seal checkpoint SHA and eligible packet IDs','Source-only permission check','Author-confirmed fixed config','All failures retained'])
    js(P48/'study.draft.json',config)
    js(HERE/'ENGINEERING_ATTEMPTS.json',dict(client_date='2026-12-01',formal_fits=0,
        attempts=[dict(stage='S45B initial fixture',result='FAIL',reason='BW250k/SF7 analytic frame shorter than the fixed 13-chirp diagnostic context',
            resolution='Explicitly zero-pad only the synthetic out-of-format observation; estimator and quality thresholds unchanged; all 630 cases retained'),
            dict(stage='S45B known-truth suite',result='PASS',cases=630),dict(stage='S45B fractional extension',result='PASS',cases=30),
            dict(stage='S46B first six-seed gate',result='PASS',synthetic_optimizer_updates=18),
            dict(stage='S46B explicit IO/reference-feature-rank extension',result='PASS',synthetic_optimizer_updates=18),
            dict(stage='S46B fresh-process resume',result='PASS',synthetic_optimizer_updates=3),
            dict(stage='S46B permission filename/160-40 partition hardening',result='PASS',synthetic_optimizer_updates=18),
            dict(stage='S47 FR25 compatibility',result='PASS',optimizer_updates=0),dict(stage='S48 toy metrics/transforms',result='PASS',scientific_model_inference=0)],
        synthetic_optimizer_updates_across_recorded_executions=57,target_accesses=0))
    write(HERE/'CONTRIBUTION_EVIDENCE_PLAN.zh-CN.md','''# 保留已有贡献，以更强证据建立设计规律

本轮基线680df62。已有论文、Frozen结果、图和第一轮审计保持字节不变。本轮正式训练0次；新增内容是研究审计和可执行的合成工程验证，不是把机制假设提前写成论文结论。

## 已成立的贡献

HStem 在共同 RF 表示、紧凑参数预算、相同 token 网格和注意力后端下，通过渐进局部聚合改善了跨接收机闭集识别。相对同名义支持的密集 LP，六组平均提升2.835pp；BN×GELU有1.350pp交互；去GELU仍领先2.083pp，去BN/GELU仍领先2.243pp；最终TX类间/类内比为5.449，对参数控制Patch-Lite为4.270。它们分别支持性能、组合效应和判别特征构造，不需要因为增加新对照而全部归零。

参数效率也是实际贡献：有限参数可以配置到不同分辨率上的局部计算。它与最小MAC/最小单包延迟不是同一个目标；原论文的实测成本与不利的单包延迟结果仍保留。新的研究应解释这种资源配置，而不是通过重新命名宣称所有成本都更低。

新附件的WiSig数字需要按实际协议取长补短：当前冻结表的频偏掉分优势为5.05pp，相同内容时移对照为3.51pp；不把附件中的5.06/0.72直接写入新稿。天然输入差值的区间仍含0。不同时间位移/裁损对照不混成同一个机制结论。

## 本轮实际加强了什么

1. 计算匹配候选完成实际实现：134190参数、42467328 tokenizer Conv MAC、初始化输出投影秩64。六组公共初始化、梯度、源域角色/文件/160-40权限、完整磁盘恢复通过；另完成全新Python进程CUDA恢复。原密集LP保留，新候选是预算证据的补充。
2. 物理处理从“怀疑有问题”推进到有测量的有限结论：630组真值测试、30组分数定时测试及75个允许源窗口已核验。源端名义chirp相容、TrueIB无明显大范围误套迹象；不因此强加CFO校正或把OSU低分单独归因同步。
3. S47四模型保持24次预算，以CM-LP-FR替换辅助Patch-Lite，主要问题更明确地指向跨采集系统下的计算预算比较。物理/事件协议未完成项先解决，避免用模型训练代替数据核验。
4. S48研究区分“低漂移”和“强判别性”，实现共同内容控制与防塌缩指标。真实模型研究尚未运行，不能将合成指标测试当作HStem机制结果。

## 结果怎样成为更强的贡献

若预算匹配后HStem仍领先、独立系统可复现、扰动下保留TX分离，则可逐层支持渐进局部聚合的效益与适用条件。若CM-LP-FR追平，仍能形成有用规律：高分辨率的通道处理也是有效的RF构造方式，原层次结构的参数效率/性能证据保留，机制归因变得更具体。

同样，若特征漂移不更小而TX分离更强，不必改写成“接收机不变性失败导致方法无效”；应解释为判别表示的改善。研究价值在于建立何种局部构造在何种预算和信号条件下有效的规律。创新主张随真实结果细化，不以增加防御性段落来替代证据。

## 下一步建议

| 项目 | 建议 | 具体含义 |
|---|---|---|
| S46-B | GO | 唯一候选可进入作者冻结审阅，工程核验已完成；本轮不训练。 |
| S45-B/S47 | MODIFY | 保留原处理；补RX2源域及绝对事件/时钟界限，锁共同包/频带，再冻结24次。 |
| S48 | GO for design | 指标和变换可供已封存源模型研究；真实checkpoint/包ID/config封存前不作结论。 |
| 全量CFO校正直接入分类 | STOP | 目前仅作诊断，不默认去除TX相关频偏会有利。 |

论文当前13页主稿、6页补材及Overleaf包不变。核心科研仍沿已有贡献向前推进；这份文件是研究路线，不是新的摘要或投稿保证。
''')
    write(HERE/'SOFTWARE_AND_SOURCES.md','''# Software and primary sources

Engineering environment: Python 3.11.8, PyTorch 2.5.0+cu124, NVIDIA RTX 4060 Laptop GPU. Exact tool/library versions used by audit plotting are stored in its manifest. No package installation or research-model training is required for the reports.

Synthetic physics: original bounded analytic code in research/s45b_physics_protocol. It is not a reproduction of a complete production LoRa decoder. Background sources verified on 2026-12-01:

- M. Xhonneux, O. Afisiadis, D. Bol, and J. Louveaux, “A Low-Complexity LoRa Synchronization Algorithm Robust to Sampling Time Offsets,” DOI 10.1109/JIOT.2021.3101002. [Author manuscript](https://arxiv.org/abs/1912.11344).
- J. Tapparel and A. Burg, “LoRa Fine Synchronization with Two-Pass Time and Frequency Offset Estimation,” Asilomar 2024, pp. 1802–1806, DOI 10.1109/IEEECONF60004.2024.10942846. [Author manuscript](https://arxiv.org/abs/2502.08485).

Audit plots follow the local scientific-visualization skill's raw-data/provenance, honest-scale and render-review workflow. Its procedural source is acknowledged in this software/report package, not added to the frozen manuscript:

T. Kassis, V. Agarwal, Y. He, D. Patel, and A. M. Brueckner (2026), “Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents.” [doi:10.48550/arXiv.2609.00065](https://doi.org/10.48550/arXiv.2609.00065). Title, authors, year and latest revision were verified against the current arXiv record on 2026-12-01. This procedural citation is not evidence for HStem's scientific claims.
''')
    print('Second-round stage reports, fixed candidate/amendment drafts and contribution plan compiled from measured gates.',flush=True)

if __name__=='__main__':main()
