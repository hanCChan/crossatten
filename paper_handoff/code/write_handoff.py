"""Generate factual Chinese briefs, LaTeX tables, and a standalone figure review document."""
import csv,json,re,shutil
from pathlib import Path
from collect_evidence import OUT,ROOT,BASE,md,write_csv,write_json

def rows(rel):
 with (OUT/rel).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def load(rel):return json.loads((OUT/rel).read_text(encoding='utf-8'))
def num(x):return '--' if x in ('',None) else f'{float(x):.3f}'
def escape(s):
 return str(s).replace('_',r'\_').replace('%',r'\%').replace('&',r'\&')
def table(path,head,records,columns):
 text=[r'\begin{tabular}{'+columns+'}',r'\toprule',' & '.join(head)+r'\\',r'\midrule']
 text+=[' & '.join(map(str,r))+r'\\' for r in records];text += [r'\bottomrule',r'\end{tabular}']
 (OUT/'tables'/path).write_text('\n'.join(text)+'\n',encoding='utf-8')

def main():
 d=load('data/HANDOFF_DATA.json');eight=d['eight_tasks'];results=d['results']
 display={'TMC':'Shen TMC 2024','TIFS22':'Shen TIFS 2022','Federated':'Shen Federated TIFS 2024','OSU':'OSU LoRa','ManyRx':'WiSig ManyRx','ManySig':'WiSig ManySig'}
 lines=['| 数据集/任务 | HStem Acc | Macro-F1 | 种子 SD | FR Acc | ΔFR pp | 最强合格外部 | 外部 Acc | Δ外部 pp |','|---|---:|---:|---:|---:|---:|---|---:|---:|']
 for r in eight:
  lines.append(f"| {display[r['evaluation_entry']]} / {r['task']} | {r['HStem_accuracy_pct']:.3f} | {r['HStem_macro_f1_pct']:.3f} | {r['HStem_seed_sd_pp']:.3f} | {r['FR_accuracy_pct']:.3f} | {r['structural_delta_pp']:+.3f} | {r['strongest_external']} | {r['external_accuracy_pct']:.3f} | {r['external_delta_pp']:+.3f} |")
 md('FINAL_RESEARCH_FACTS.zh-CN.md',f'''# 最终科研事实：TMC 论文重构交付

科研事实基线为 `{BASE}`，分支 `exp/s65-final-experiment-acceptance`。本包面向 IEEE Transactions on Mobile Computing（TMC）；附件中的 TIFS 指向已由用户最新要求覆盖。本包整理事实与图表，不是正式英文论文。新增训练为零，未进行新模型推理或访问目标 IQ。

独立数据集为 Shen TMC 2024、Shen TIFS 2022、Shen Federated TIFS 2024、OSU LoRa、WiSig，共五个。ManyRx/ManySig 是同一 WiSig 数据集的两个子集；共六个评测条目、八项任务。TMC 是反复研究的开发数据，TIFS22 是同接收机跨信道任务，Federated 是两个单源硬件迁移方向而非联邦训练，OSU 是单 B210 跨位置，WiSig 提供 CR/CRD 扩展。

## 冻结主结果

{chr(10).join(lines)}

所有指标单位为百分比；差值单位为百分点（pp）。三种子样本 SD 在每种子内先完成已登记的域/折平均，不是新接收机总体的置信区间。逐条结果、最差域及方法资格见 `FINAL_EXPERIMENT_RESULTS.csv`；没有报告的指标保留空白，原因见 `data/UNREPORTED_FIELDS.csv`。各任务的最差 RX、最差信道、最差方向、最差位置不视为同一种统计量。

HStem 高于最强合格本地外部方法的任务为 7/8，高于等计算 FR 的任务为 5/8。OSU、ManyRx CR 和 ManySig CRD 的负结构差异必须保留。比较对象是本地固定协议下合格方法配置，不能推广为所有发表协议上的 SOTA。TIFS22 HStem SD 为 8.555 pp；原发表 Ma 的异协议参考值与本地结果必须分列。

## 方法配置与论文家族

{chr(10).join('- '+r['evaluation_entry']+'：'+r['qualified_method_configurations']+' 种外部配置，'+r['independent_paper_families']+' 个独立家族；'+r['method_configuration_names'] for r in d['counts'])}

FR、Long-Patch 是内部对照，不计外部方法。CE/DANN 共享论文来源，FAN/IB-RFF 同属一个家族。`tables/METHOD_COUNTS.csv` 保留原资格清单及被排除的方法；所有失败/待定种子仍在事实表与资格证据中。

## 证据读取顺序

1. `FINAL_EXPERIMENT_RESULTS.csv` 和 `data/EIGHT_TASK_COMPARISON.csv`：完整结果与主要对照。
2. `SOURCE_INDEX.json`：源文件、SHA-256、基线 commit，以及文件是否与该 commit 字节一致。
3. `FIT_PROVENANCE_INDEX.csv`：训练登记/封存、权重哈希及历史可用性；该索引含重叠来源，行数不是独立训练次数。
4. `PREDICTION_FILE_INDEX.csv`：实际预测容器及摘要，未访问 IQ、未重复推理。索引容器数与一次预测事件数不可互换。
5. `sources/`：可供 Claude 直接读取的原 CSV、JSON、代码、报告与当前稿件快照。大型权重由已有 Release 提供，包内不复制原始 IQ。

最终核心 HStem/FR 为 S61 的 78 个封存 fit，加 OSU S51-C 的 6 个 HStem/FR fit，共 84 个；OSU 的 3 个 Long-Patch 和 6 个 no-CFO fit 单独计数。S65 对此前 78 个核心 fit 和 74 个保护确认产物有哈希验收记录；这不等同于本包重新执行全部训练或全部推理。
''')
 layers=rows('data/ACTUAL_HSTEM_LAYERS.csv')
 layer_lines=['| 实例 | 层 | 核/步长 | 通道 | 长度 | 层参数 | Conv MAC/包 |','|---|---:|---|---|---|---:|---:|']
 for r in layers:layer_lines.append(f"| {r['dataset']} | {r['stage']} | {r['kernel']}/{r['stride']} | {r['in_channels']}→{r['out_channels']} | {r['input_length']}→{r['output_length']} | {r['stage_parameters']} | {int(r['conv_MAC_per_packet']):,} |")
 md('FINAL_MODEL_AND_TRAINING.zh-CN.md',r'''# 冻结模型、理论和训练

结构来源以 `sources/research/s65_external_audit/evidence/FINAL_HSTEM_ACTUAL_MODEL_METADATA.json` 为准。该元数据针对真实 checkpoint 的三种实例核查，不能使用旧 `FINAL_MODEL_CONFIG.json` 内过时的 WiSig 派生长度。`data/ACTUAL_PARAMETER_SHAPES.csv` 逐项列出三份冻结 CPU state_dict 的参数名称、形状、元素数、BN 缓冲区与 checkpoint SHA-256；参数总数分别核对为 133,690 / 86,586 / 86,326（TMC / ManyRx / ManySig），没有构造网络、进行前向或访问 GPU。

## 实际四阶段

'''+chr(10).join(layer_lines)+r'''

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
''')
 hist=load('data/HISTORICAL_KERNEL_CONTROLS.json');histrows=hist['values']['arms']
 write_csv('data/HISTORICAL_BN_GELU_RESULTS.csv',[dict(**r,source_commit=hist['origin']['commit'],recipe_scope='historical S22; not final A2') for r in histrows])
 ab=rows('data/FINAL_ABLATIONS.csv')
 abtxt='\n'.join(f"| {r['phase']} | {r['variant']} | {float(r['accuracy_pct']):.3f} | {float(r['seed_SD_pp']):.3f} | {float(r['worst_RX_accuracy_pct']):.3f} |" for r in ab)
 md('FINAL_ABLATION_AND_MECHANISM.zh-CN.md',f'''# 消融和机制证据

## 冻结配方下的 TMC 证据

| 阶段 | 配置 | Accuracy % | 种子 SD pp | 最差RX % |
|---|---|---:|---:|---:|
{abtxt}

深度研究为精确/近似预算匹配下的深度与分配比较；二阶段还含分组投影，宽度/卷积核也不同。它不是其他因素完全不变的纯深度实验，也不证明四层全局最优。来源 `sources/research/s60_depth/S60B_RESULTS.zh-CN.md` 和 `data/FINAL_ABLATIONS.csv`。

HStem 的 A→A2 收益1.450 pp，FR为2.597 pp，结构差距从1.887降至0.740 pp，交互差为−1.147 pp；不能宣称超加性协同。A2下最差RX HStem96.050、FR92.017，差4.033 pp。单因素 no-CFO 的平均准确率98.707略高于完整A2的98.628，但完整A2按登记的鲁棒性、SD等综合规则保留。

## 历史机制资产

`data/HISTORICAL_STRUCTURE.json` 保留 HStem/Patch-Lite/Long-Patch、历史同支持/参数匹配结果及原条件置信区间；`data/HISTORICAL_KERNEL_CONTROLS.json` 与 `data/HISTORICAL_BN_GELU_RESULTS.csv` 保留S22局部支持、BN相关臂与contrast；`data/HISTORICAL_FACTORIAL.json` 保留历史S28配置。每份文件自带原commit/路径/sha256。旧H0约97.335%的曲线、混淆矩阵、bootstrap和PCA仅对应旧权重，不得替换成98.628%的标题后继续使用。

历史臂含义：H0为完整HStem，P0为Patch-Lite，H1为插值展开的Overlap-Patch，H2去掉tokenizer三个BN；S1为256→340→256的满秩平滑参数化，S2将BN替换为仅保留通道仿射。H0−S2不能分离批统计、运行统计和优化动力学。H3（NoGELU）在S21登记为条件候选，但summary的H3_executed=false、README说明执行器不允许运行；S22也明确停止、不追加H3。未找到与冻结最终配方等价的已完成独立GELU消融数值，因此不把附件的“BN/GELU均已完成”概括照录，也不补跑。

正文的机制论证应优先引用最新同输入/后端、等tokenizer算术的FR对照；历史BN、局部支持和表征证据以补充材料独立小节给出，并按原条件解释。GELU仅有上述理论分析及未执行登记，不列为已完成消融。

## OSU：诊断与已完成干预

S51/S52曾观察到TX1/TX3与TX6/TX7的频偏分布重叠增大，属于诊断性关联证据。最新6次A2-no-CFO干预是独立的开发阶段补充实验，观察过OSU目标结果后登记：两个结构×三个固定种子，200轮，其他A2组件保持。

HStem去CFO：办公室82.750→99.000%，室外96.333→64.583%，室内100→90%，总体93.028→84.528%。TX1召回1.667→100%，TX7为26.667→100%。FR总体93.806→82.472%，办公室85.167→94.500%。这支持当前协议下的判别性/扰动鲁棒性权衡；不证明CFO是唯一原因，也不支持继续按目标分数搜索CFO范围。

所有细节、种子SD和设备结果见 `sources/research/s52_balance/results/OSU_CFO_ABLATION_REPORT.zh-CN.md`、对应CSV及封存。主表继续使用原完整A2，不以事后最高分替换。

## 另外两项历史OSU负结果

`sources/research/s65_external_audit/results/OSU_SCOPE_AUDIT.csv` 的前两条历史记录保留：S49的22TX Outdoor_DiffTx为24/24 fit，HStem Accuracy27.40%、Macro-F1为22.43%，Shen-CE为33.17%/29.71%，低5.77pp；RX2 TX11仅4包并保留低覆盖标记。S50原AWGN配方为12/12 fit，HStem84.19%/79.01%，Ma89.94%/88.31%。这两个旧配方/类别协议不与冻结主表的十类OSU A2结果混合。S49的25类草案仍是未授权0/24。

该范围CSV末行仍写着“Current_final_main_table_OSU_coverage=GAP/no final A2”，属于过时快照，与已封存S51-C和最终OSU八方法比较矛盾；本包保留原文件，但当前结论以OSU_FINAL_COMPARISON_SEAL及最终结果CSV为准，不能继续引用该末行为“OSU未做A2”的证据。冲突摘要见data/EVIDENCE_CONFLICTS.csv。
''')
 claims=[
 ('C01','五个独立数据集、六条目、八任务','FINAL_EXPERIMENT_RESULTS.csv; tables/METHOD_COUNTS.csv','supported','ManyRx/ManySig不是独立数据集'),
 ('C02','HStem在7/8任务高于最强合格本地外部配置','data/EIGHT_TASK_COMPARISON.csv','supported','不是跨发表协议的全局SOTA；OSU负结果保留'),
 ('C03','HStem在5/8任务高于FR','data/EIGHT_TASK_COMPARISON.csv','supported','OSU/ManyRx CR/ManySig CRD为负'),
 ('C04','相同tokenizer算术下TMC/Federated/Channel结构收益','data/ACTUAL_HSTEM_LAYERS.csv; FINAL_EXPERIMENT_RESULTS.csv','supported_with_scope','WiSig FR只按其固定算术匹配，不宣称全波形参数精确匹配'),
 ('C05','TMC batch128延迟与显存优势','data/CORE_EFFICIENCY.csv','supported_with_scope','单4060 FP32原计时边界；batch1优势不普遍'),
 ('C06','四阶段优于登记的2/3/5候选综合规则','data/FINAL_ABLATIONS.csv','supported_with_scope','不是纯深度干预或全局最优'),
 ('C07','A2与HStem具有超加性协同','data/FINAL_ABLATIONS.csv','not_supported','FR增强收益更大；交互差为负'),
 ('C08','Jacobian表达输入相关性','FINAL_MODEL_AND_TRAINING.zh-CN.md; sources/publication/tifs_hstem/main.tex','analytic','不推出接收机不变性；BN冻结与共同H0前提'),
 ('C09','OSU CFO存在判别性/鲁棒性权衡','sources/research/s52_balance/results/OSU_CFO_ABLATION_REPORT.zh-CN.md','supported_with_scope','事后补充；不能泛化为唯一原因'),
 ('C10','所有权重均可重新推理','sources/research/s65_external_audit/results/HISTORICAL_WIFI_ARTIFACT_AUDIT.csv','not_supported','96组历史WiSig权重缺失；预测复算不等于权重复验'),
 ('C11','保护RX是历史从未使用的独立盲测','sources/research/s65_external_audit/evidence/FROZEN_REUSE_VERIFICATION.json','not_supported','仅对本轮冻结选择受保护；历史接触保留'),
 ('C12','HStem在所有方法中计算效率最好','data/OSU_COMPARISON.csv','not_supported','OSU集中式对比方法更快且MAC更低'),
 ('C13','已有最终HStem配方的独立去GELU结果','sources/21-hstem-mechanisms/summary.json; sources/21-hstem-mechanisms/README.zh-CN.md','not_supported','H3明确未执行；GELU局部Jacobian分析不等于实验消融'),
 ]
 write_csv('CLAIM_EVIDENCE_MATRIX.csv',[dict(claim_id=i,claim=c,evidence=e,status=s,qualification=q,source_commit=BASE,raw_source_index='SOURCE_INDEX.json',weights='FIT_PROVENANCE_INDEX.csv',predictions='PREDICTION_FILE_INDEX.csv') for i,c,e,s,q in claims])
 revisions=[]
 for rel in ('publication/tifs_hstem/main.tex','publication/tifs_hstem/supplement.tex'):
  text=(OUT/'sources'/rel).read_text(encoding='utf-8').splitlines()
  for n,line in enumerate(text,1):
   match=re.search(r'\\(subsection|section)\{([^}]+)\}',line)
   if match:
    title=match[2];action='保留数学定义并核对最终实现' if any(w in title for w in ['Receive Chain','Identification Task','Local Input','Convolution-Path','Fixed RF','Hierarchical Stages']) else '重写或替换为最终证据'
    revisions.append(dict(file=rel,line=n,section=title,action=action,evidence='CLAIM_EVIDENCE_MATRIX.csv; SOURCE_INDEX.json'))
 write_csv('data/SECTION_REVISION_INDEX.csv',revisions)
 md('MANUSCRIPT_REVISION_MAP.zh-CN.md','''# 旧稿修改索引

当前本地 `main.tex` 已含98.628%及FR对照，不能沿用附件关于“仍为97.333%”的旧判断。本包逐字保存当前工作区main/supplement及其SHA-256，并标注与科研基线commit是否一致。没有改动正式英文稿。逐节行号见 `data/SECTION_REVISION_INDEX.csv`。

| 位置 | 处理 | 证据/新资产 |
|---|---|---|
| 文档类与页边距 | 经TMC模板选择器核对Computer Society期刊模式；移除当前正式稿的手工geometry边距覆盖，勿用压字距/负间距凑页数；作者信息按提交系统要求处理 | references/TMC_FORMAT_AND_FIGURE_GUIDE.zh-CN.md |
| 标题、摘要、引言 | 重写适用范围；面向移动/异构接收端的资源约束问题，保留三项有证据的贡献；去除四数据家族/七任务旧数量 | FINAL_RESEARCH_FACTS；C01–C05 |
| Related Work | 保留RFFI原文，明确CvT、Early Convolutions已研究卷积embedding；不声称首次CNN+Transformer；区分受控RF计算分配研究 | references/RELATED_WORK_BOUNDARIES.zh-CN.md |
| 系统模型及RF五视图 | 保留数学定义，补明Wi-Fi前端与跨位置/日期任务；支持只在冻结BN五视图卷积路径上定义 | FINAL_MODEL_AND_TRAINING；fig1/fig2 |
| Jacobian与仿射对照 | 保留共同H0、推理态BN、局部一阶近似；FR不可画作纯仿射LP；删除从表达差异直接推出不变性的措辞 | C08 |
| Experimental Setup（当前约195行起） | 五独立数据集/六条目/八任务；OSU单B210不是跨RX；更新全部外部配置及家族数 | FINAL_EXPERIMENT_RESULTS；METHOD_COUNTS |
| Main Results | 用最终八任务表替换七任务表；保留OSU和三项负FR差异；展示TIFS22大SD | fig3；tables/main_results.tex |
| Ablation | 正文用S60/S61；历史BN、LP、PCA和CI移补充，标明去GELU的H3未执行；不能仅换总准确率继续复用旧图 | fig5；FINAL_ABLATION_AND_MECHANISM |
| Resource Cost | 明确95.028M与94.766M的计数差别；不同计时边界分面；承认OSU更快的集中式对比基线 | fig4；计量协议原文件 |
| Confirmation（当前约286行起） | 用既有74产物哈希验收替换“in progress”，保留历史接触；不新增保护IQ读取 | FROZEN_REUSE_VERIFICATION |
| OSU机制（新增小节） | 完整A2与no-CFO配对；办公室收益和室外损失并陈，标明事后开发实验 | fig6；OSU六次封存 |
| Discussion/Conclusion | 移动系统意义与已测GPU代价分开；不把GPU结果包装为手机能耗测量；陈述适用边界 | LIMITATIONS_AND_DISCLOSURES |
| Supplement | 更新TIFS22旧“三方法/repair running”、保护确认pending、历史MAC/TF32等状态；保留失败种子及类集合F1约定 | 原supplement快照；最终资格与预测审计 |
| Code Availability（当前末尾） | 更新为实际事实分支exp/s65-final-experiment-acceptance与基线commit；不要继续写writing/tifs-hstem-submission | SOURCE_INDEX |

附件提到的“13页旧PDF”未作为本轮可读取的PDF文件提供，未虚构其逐页审查。以上索引以本地实际TeX为准，不把现有未提交编辑与GitHub旧稿混为一份。Claude可直接读取 `sources/publication/tifs_hstem/` 两份正文快照。
''')
 md('LIMITATIONS_AND_DISCLOSURES.zh-CN.md','''# 投稿边界与需披露事项

1. **历史数据接触**：TMC是反复研究的开发数据。保护RX只针对当前冻结选择，存在历史研究记录；74份确认产物的既有哈希验收不等于从未使用或重新独立盲测。
2. **WiSig权重**：96组历史权重缺失是已有事实。保存预测、日志和配置支持指标复算，不能保证所有方法可直接重新推理；不靠重复训练掩盖缺失。参考原历史审计及FIT索引，空权重摘要明确表示不可用/未恢复。
3. **基线资格**：保留G3失败/待定ASKNet-LoRa及其他低分类覆盖种子，不能只选择成功种子。配置数与论文家族数分开。通过源学习审查不等于已达到原论文最优收敛。
4. **协议**：TIFS22原论文预训练/开放集与当前360/40、固定设备协议不同。Federated是单源双向适配，Cai w0等方法名保留本地适配标签；已发表异协议数值不是新的本地基线。
5. **统计量**：SD以三固定种子为单位、域内先平均。ManyRx存在九类切片，原sklearn present-label Macro-F1与固定全部类复算需并列，不擅自修改已封存主成绩。最差域定义随任务变化。
6. **结构设计**：32 token、两MHA为固定保留设计，未全搜索。深度候选在分组/宽度/核上也变化；FR与HStem不是除层次顺序外逐层完全相同。Jacobian分析不证明普遍域不变性。
7. **不利结果**：OSU外部方法优于HStem；WiSig有两项FR负差异，连同OSU共三项，TIFS22有较大种子波动。no-CFO虽恢复办公室设备，室外与总体明显退化；主表不变。
8. **效率**：只报告原设备/精度/批大小/输入边界的测量，不合并A100和4060记录；没有手机、嵌入式网关或能耗实测。MAC不是完整运算量，参数少不保证每包时延最低。图4主动显示更快的OSU外部方法。
9. **历史机制**：旧A/TF32、包预算下的BN、局部支持、PCA、CI、混淆矩阵仅对其原权重有效，不以新准确率数字重新命名。去GELU的H3明确未执行；不将理论Jacobian分析当成实验消融。A/A2不匹配视图计算量。
10. **归档**：本地ZIP存在不等于远端完成。`references/REMOTE_ARCHIVE_VERIFICATION.json`与`tables/REMOTE_ARCHIVE_PARTS.csv`记录实际核对时刻；未验收的分卷不能宣称已上传。`data/S65_ARCHIVE_MEMBER_INDEX.csv`将3,541个成员映射至分卷，含288个checkpoint文件（不是独立fit数）；成员SHA来自原内置清单，另以整个ZIP的远端SHA验收。历史S49/S50的实时状态以`references/LEGACY_OSU_ARCHIVE_VERIFICATION.json`为准，sources内原验收JSON仅表示其封存时点。
11. **任务范围**：闭集、已同步输入、所列波形与环境；未完成开放集新TX、欺骗攻击和同步前识别。不能凭分类准确率声称完整安全系统已经验证。
''')
 table('main_results.tex',['Task','HStem Acc.','Macro-F1','SD','FR Acc.','External best'],
       [[escape(r['evaluation_entry']+' '+r['task']),num(r['HStem_accuracy_pct']),num(r['HStem_macro_f1_pct']),num(r['HStem_seed_sd_pp']),num(r['FR_accuracy_pct']),num(r['external_accuracy_pct'])] for r in eight],'lrrrrr')
 for dataset in display:
  rr=[r for r in results if r['evaluation_entry']==dataset]
  table('all_methods_'+dataset+'.tex',['Task / method','Acc.','F1','SD','Worst','Eligible'],
     [[escape(r['task']+' / '+r['method']),num(r['accuracy_pct']),num(r['macro_f1_pct']),num(r['accuracy_seed_sd_pp']),num(r['worst_domain_accuracy_pct']),'yes' if r['eligible'] else 'no'] for r in rr],'lrrrrl')
  # Keep a full-width first column that can wrap long adapted method names.
  path=OUT/'tables'/('all_methods_'+dataset+'.tex')
  source=path.read_text(encoding='utf-8').replace(r'\begin{tabular}{lrrrrl}',r'\begin{tabularx}{\textwidth}{@{}Xrrrrl@{}}').replace(r'\end{tabular}',r'\end{tabularx}')
  path.write_text(source,encoding='utf-8')
 table('ablation.tex',['Phase / variant','Acc.','F1','SD','Worst RX'],[[escape(r['phase']+' / '+r['variant']),num(r['accuracy_pct']),num(r['macro_f1_pct']),num(r['seed_SD_pp']),num(r['worst_RX_accuracy_pct'])] for r in ab],'lrrrr')
 table('architecture.tex',['Waveform','Stage','k/s','Channels','Length','Parameters','Conv MAC'],
       [[r['dataset'],r['stage'],r['kernel']+'/'+r['stride'],r['in_channels']+'--'+r['out_channels'],r['output_length'],r['stage_parameters'],r['conv_MAC_per_packet']] for r in layers],'llrrrrr')
 captions=load('figures/CAPTIONS.json')
 latex=[r'\documentclass[10pt,journal,compsoc]{IEEEtran}',r'\usepackage[T1]{fontenc}',r'\usepackage{graphicx,booktabs,amsmath,url}',
        r'\usepackage[hidelinks]{hyperref}',r'\begin{document}',r'\title{HStem: TMC Figure Review Sheets}',r'\author{}',r'\maketitle',
        r'\noindent This is a figure and evidence handoff, not a submission manuscript. Data are pinned to commit \texttt{2a5a3c49}; no new training was performed.']
 for name,caption in captions.items():
  latex += [r'\begin{figure*}[!t]\centering',r'\includegraphics[width=\textwidth]{../figures/'+name+'.pdf}',r'\caption{'+escape(caption)+r'}',r'\end{figure*}',r'\clearpage']
 latex += [r'\end{document}']
 (OUT/'reviews/figure_review.tex').write_text('\n'.join(latex)+'\n',encoding='utf-8')
 table_latex=[r'\documentclass[10pt,journal,compsoc]{IEEEtran}',r'\usepackage[T1]{fontenc}',r'\usepackage{booktabs,tabularx}',r'\begin{document}']
 for path in sorted((OUT/'tables').glob('*.tex')):
  table_latex += [r'\begin{table*}[!t]\centering',r'\caption{'+escape(path.stem)+r'. Accuracy/F1 are percentages; SD is in pp. Missing fields are not zeros.}',r'\input{../tables/'+path.name+r'}',r'\end{table*}',r'\clearpage']
 table_latex += [r'\end{document}']
 (OUT/'reviews/table_review.tex').write_text('\n'.join(table_latex)+'\n',encoding='utf-8')
 shutil.copyfile(OUT/'sources/publication/tifs_hstem/references.bib',OUT/'references/EXISTING_MANUSCRIPT_REFERENCES.bib')
 md('references/RELATED_WORK_BOUNDARIES.zh-CN.md','''# 相关工作与新颖性边界

- CvT 已提出卷积token embedding和卷积投影，不能将“卷积+Transformer”或渐进卷积embedding本身包装成首次提出。原文：https://openaccess.thecvf.com/content/ICCV2021/papers/Wu_CvT_Introducing_Convolutions_to_Vision_Transformers_ICCV_2021_paper.pdf
- Early Convolutions Help Transformers See Better 已研究早期多层卷积stem。原文：https://proceedings.neurips.cc/paper_files/paper/2021/file/ff1418e8cc993fe8abcfe3ce2003e5c5-Paper.pdf
- 本工作的待写主线是RF场景下、固定token几何/后端/算术约束的计算分配研究，并由正负域迁移结果限定适用范围；不能仅靠实验数量预判原创性或录用。
- 现有稿件bib原样保存在 EXISTING_MANUSCRIPT_REFERENCES.bib，属于继承引用，不能把“已复制”当成所有DOI和作者均重新核验。Claude须回到原文核对每个新颖性比较。
- 制图过程参考 Scientific Agent Skills（Kassis, Agarwal, He, Patel, Brueckner, 2026）；已核查arXiv当前记录，见https://doi.org/10.48550/arXiv.2609.00065。本条为工具/软件溯源，不是RF方法原创性证据，也未自动加入正式论文。
''')
 md('references/TMC_FORMAT_AND_FIGURE_GUIDE.zh-CN.md','''# TMC 图表与排版核对（2026-12-11）

目标期刊是 IEEE Transactions on Mobile Computing（regular research article）；不是附件中的TIFS。本交付仅提供论文事实、矢量图和表格，未改正式稿。

图形依据已读取的 IEEE Author Center 官方说明：

- 单栏3.5英寸（88.9mm），双栏7.16英寸（约182mm）；本包六幅主图均按双栏宽度制作。https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/resolution-and-size/
- 矢量投稿PDF，SVG作为可编辑源稿，不把SVG直接当作IEEE列明的投稿格式。推荐字体Arial/Times New Roman等；PDF嵌入字体，成图文字以约9–10pt为目标，少量次级注释为8.5–9pt。https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/file-formatting/
- 白底、实线框、细线、低饱和蓝/棕/灰；不用渐变、阴影、3D、装饰性AI图标。颜色同时配合形状/线型。柱图从零起，点图使用截取范围时在图注说明。所有误差条明确是种子SD，图6只显示均值并给底层SD表。https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/
- 模型图由矢量形状和文本重绘；科学数据图由CSV直接生成，无生成式图像用于数据表达。paper-banana在当前本地skill目录中未找到，因此没有声称调用它。

`reviews/figure_review.tex` 使用已安装 IEEEtran 的 `[10pt,journal,compsoc]` 期刊模式，未用geometry或负间距修改正文边距；这是一份图表阅读样张，不是已通过投稿检查的完整稿。正式模板应经 IEEE Template Selector 按TMC确认：https://template-selector.ieee.org/

TMC专属投稿页在本轮浏览中仅返回动态空壳/不可用正文，未把第三方转述的12/18页或收费数字当作已核实规则。暂以12页作为内部压缩目标，页数、初投稿/修回/终稿限制、作者信息/匿名要求和超页政策须在提交系统开放时复核；本包不宣称已完成这些规则的最终验收。

TMC论证应把异构/移动接收端泛化、资源开销、鲁棒性和适用边界连到移动计算问题。GPU批处理实验不等于实际手机/网关部署或能耗实测。本文不据此新增实验。
''')
 md('README.zh-CN.md','''# 给 Claude 的读取入口

可先将 CLAUDE_READ_FIRST.zh-CN.md 交给Claude一次性阅读；它合并事实、结构训练、机制、修改索引、披露及投稿格式说明。独立文档仍完整保留。随后读取 CLAIM_EVIDENCE_MATRIX 和 FINAL_EXPERIMENT_RESULTS.csv；SOURCE_INDEX、FIT_PROVENANCE_INDEX、PREDICTION_FILE_INDEX 提供原始证据绑定。

图表：figures/ 提供六类主图 PDF/SVG 和 PNG预览；CAPTIONS.json给英文图注事实底稿。tables/为可直接引用的LaTeX片段。reviews/为IEEEtran期刊模式的图表样张、字体/矢量/视觉检查记录。不要将样张当作正式英文稿。

科研基线为 2a5a3c49，目标期刊为TMC。sources/publication/内是当前工作区正式稿的只读快照，其未提交差异单独标明；不把历史图的CI、混淆矩阵或表征图用于新权重。CPU参数形状核对不执行新推理/训练。大型模型权重引用远端归档，不包含原始IQ。分卷成员定位见data/S65_ARCHIVE_MEMBER_INDEX.csv；主归档与S49/S50的实时验收见references中的两份ARCHIVE_VERIFICATION文件。

复现交付包：在原仓库中依次执行 code/collect_evidence.py、code/export_parameter_shapes.py（CPU torch）、code/draw_figures.py、code/write_handoff.py、code/index_archive_members.py、code/verify_remote_archive.py、code/verify_and_package.py。归档核验需要既有GitHub读取权限，不执行上传；最终打包还需要已编译并渲染的reviews样张。原仓库/权重未提供时，可直接使用sources/与现成CSV/矢量输出；重新提取参数形状需要相应checkpoint。复现这些文件不要求新增训练。

此包的目标是组织已完成事实，正式英文写作由Claude据证据完成；不自动生成更强的科学结论，不添加训练任务。
''')
 print('Chinese facts, evidence matrix, revision map, table fragments and IEEEtran review source written.')

if __name__=='__main__':main()
