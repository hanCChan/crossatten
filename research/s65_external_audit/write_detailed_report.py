"""Build the fact-only final external result report from sealed review tables."""
from audit_common import *
from acceptance_policy import ACCEPTED
from registry import identity
from export import family_counts
import pandas as pd
import numpy as np


def percent(value, digits=2):
    return '—' if value == '' or pd.isna(value) else f'{float(value):.{digits}f}'


def statuses(row):
    return '/'.join(str(row.get(gate, 'PENDING')) for gate in ('G1', 'G2', 'G3', 'G4', 'G5'))


def build():
    completion = read(RESULTS/'EXTERNAL_COMPLETION_CHECK.json')
    coverage = pd.read_csv(RESULTS/'FAMILY_COVERAGE.csv').fillna('')
    results = pd.read_csv(RESULTS/'FINAL_EXTERNAL_RESULTS.csv').fillna('')
    source = pd.read_csv(RESULTS/'SOURCE_TRAINING_QUALIFICATION.csv').fillna('')
    costs = pd.read_csv(RESULTS/'MODEL_COST_ACCOUNTING.csv').fillna('')
    inference_path = RESULTS/'INFERENCE_COSTS.csv'
    inference = pd.read_csv(inference_path).fillna('') if inference_path.exists() else pd.DataFrame()
    checklist = pd.read_csv(RESULTS/'FINAL_ACCEPTANCE_CHECKLIST.csv').fillna('')
    supplementary = read(EVIDENCE/'LORA_SUPPLEMENT_REGISTRATION.json')['jobs']
    failed = list((EXEC/'lora_supplement_failures').glob('*.json'))

    lines = [
        '# S65+ 外部强基线最终结果（详细）', '',
        f"生成时间：{completion['time']}。结论：**{completion['status']}**。",
        '',
        '本地登记的 33/33 个 LoRa 补充 fit 已完成且无队列异常，完整目标预测和逐 RX 指标已封存。五项均按论文家族而非显示名称计数；同一论文的变体不拆分。只有 G1–G5 全部通过，外部家族才进入覆盖数。性能指标不用于筛除方法或挑选随机种子。', '',
        '## 覆盖与结论', '',
        '| 条目 | 合格独立论文家族 | 要求 | 缺口 | 合格家族 |',
        '|---|---:|---:|---:|---|'
    ]
    qualified = {}
    for row in coverage.to_dict('records'):
        dataset = row['dataset']
        subset = results[(results.dataset == dataset) & results.external.astype(bool) & results.applicable.astype(bool)]
        families = sorted({r['method_family_id'] for r in subset.to_dict('records')
                           if all(r.get(gate, 'PENDING') in ACCEPTED for gate in ('G1', 'G2', 'G3', 'G4', 'G5'))})
        family_methods = []
        for family in families:
            family_methods.append('/'.join(sorted(set(subset[subset.method_family_id == family].method))))
        qualified[dataset] = family_methods
        lines.append(f"| {dataset} | {row['G1_to_G5_qualified_families']} | 5 | {row['remaining']} | {', '.join(family_methods) if family_methods else '—'} |")
    lines += ['',
        'TMC 和 Federated 各缺一个家族。ASKNet 的固定完整 cohort 保留，但不能计数：TMC 的 2/6 个源 fit 和 Federated 的 1/6 个源 fit 未通过逐类覆盖审查，结果为 G3=PENDING。其余种子没有替代失败种子。Shen TIFS22 Triplet 在 Federated 虽然完整六个方向/种子的源学习通过，但目标准确率仅 15.27%；这被保留为目标跨硬件泛化结果，不改用目标分数重训或排除。', '',
        '本轮新补足的 TIFS22 家族包括原生 Triplet-CIS、LoRa 适配 WaveMLP 和作者 SimCLR 核心的集中式对比学习。ASKNet 的失败/待审查 cohort 和 FCN 的历史塌缩记录仍单独保留。', '',
        '## 统一协议目标结果', '',
        '表中数值均来自冻结目标评测或可信历史逐包输出的重新计算。Accuracy、Macro-F1 和最差 RX 用百分比；种子 SD 为百分点。TIFS22 的一行是同一物理 RX 的十个固定信道场景均值，不代表十个 RX。ManyRx/ManySig 按 CR、CRD 分列。家族即使 G3 失败也列出其结果。', ''
    ]
    ordered = [('TMC', None), ('TIFS22', None), ('Federated', None),
               ('ManyRx', 'CR'), ('ManyRx', 'CRD'), ('ManySig', 'CR'), ('ManySig', 'CRD')]
    for dataset, task in ordered:
        subset = results[results.dataset == dataset]
        if task is not None:
            subset = subset[subset.task == task]
        label = dataset if task is None else f'{dataset} — {task}'
        lines += [f'### {label}', '',
                  '| 外部方法 | 论文家族 | Accuracy | Macro-F1 | Seed SD | 最差 RX | G1/G2/G3/G4/G5 |',
                  '|---|---|---:|---:|---:|---:|---|']
        for row in subset.sort_values(['accuracy_pct', 'method'], ascending=[False, True]).to_dict('records'):
            fam = identity(row['method'])['method_family_id']
            lines.append(f"| {row['method']} | {fam} | {percent(row['accuracy_pct'])} | {percent(row['macro_f1_pct'])} | {percent(row['seed_SD_pp'])} | {percent(row['worst_RX_accuracy_pct'])} | {statuses(row)} |")
        lines.append('')

    lines += ['## LoRa 补充训练源域审查', '',
              '每行是一个固定论文方法/任务 cohort。`G3通过/登记`列完整保留种子；有一个种子待审查时，cohort 不进入覆盖数。准确率为源验证集；不是目标分数门槛。']
    source_jobs = pd.DataFrame(supplementary)
    if 'fold' in source:
        source['fold_key'] = source['fold'].astype(str)
    else:
        source['fold_key'] = ''
    for (method, registered_dataset), group_jobs in source_jobs.groupby(['method', 'dataset'], sort=True):
        display_dataset = 'Federated' if str(registered_dataset).startswith('Fed_') else registered_dataset
        folds = {str(v) for v in group_jobs.fold.tolist()}
        fit_group = source[(source.method == method) & (source.dataset == display_dataset) & source.fold_key.isin(folds)]
        total = len(group_jobs)
        passed = int((fit_group.G3 == 'PASS').sum())
        pending = int((fit_group.G3 == 'PENDING').sum())
        failed_g3 = int((fit_group.G3 == 'FAIL').sum())
        values = pd.to_numeric(fit_group.source_accuracy_pct, errors='coerce').dropna()
        mean = percent(values.mean()) if len(values) else '—'
        low = percent(values.min()) if len(values) else '—'
        high = percent(values.max()) if len(values) else '—'
        lines.append(f"- **{display_dataset} / {method}**：{passed}/{total} G3 通过、{pending} 待审查、{failed_g3} 失败；源验证 Accuracy 均值 {mean}%，范围 {low}–{high}%。")
    lines += ['', f'LoRa 补充队列异常文件：{len(failed)}。完整逐 seed 源指标、曲线、训练轮数、配置与检查点哈希见 `SOURCE_TRAINING_QUALIFICATION.csv`、`LORA_SUPPLEMENT_REGISTRATION.json` 和 execution archive。', '']

    lines += ['## 训练量、数据与冻结确认', '',
              f"- 既有主登记队列：{completion['completed_fits']}/{completion['registered_fits']} fits 完成。LoRa 补充队列：{completion['missing_family_LoRa_fits_complete']}/{completion['missing_family_LoRa_fits_registered']} 完成。Cai：{completion['Cai_fits_complete']}/{completion['additional_Cai_fits_registered']}（含原生均衡诊断），其中固定 w0 正式统一协议 24 fits。",
              f"- WiSig 历史记录：{completion['historical_WiSig_fit_artifacts_checked']} 个 fit 有可追溯曲线/预测并完成指标复算；本地未找到权重的 {completion['historical_WiSig_local_checkpoint_not_found']} 个均已单独披露，未重做目标推理。",
              '- HStem/A2/FR、数据划分与既有保护 RX 结果保持冻结；本轮未重新读取保护 IQ、未新增 HStem fit。保护结果只做封存哈希确认。',
              f"- 原生 Cai 均衡重建 {completion['Cai_native_equalized_reconstruction_accuracy_pct']:.3f}%，相对发表值差 {completion['Cai_native_difference_from_published_pp']:.3f} pp；作者精确 RX/抽包映射未公开。这是辅助诊断，不是统一协议通过条件。", '']

    lines += ['## 计算量与复现文件', '',
              '推理计时使用本机 NVIDIA GeForce RTX 4060 Laptop GPU、FP32、TF32 关闭；每个新完成模型 batch 1/128、5 次预热与 20 次计时。历史 WiSig 只有已归档分数且权重缺失，因此没有伪造重放计时。计时边界包含 host-device 拷贝、原生前端与适用时的源域 KNN。', '',
              '| 文件 | 内容 |', '|---|---|',
              '| `BASELINE_PAPER_REGISTRY.csv` | DOI、官方仓库、论文家族与固定源码证据 |',
              '| `FINAL_EXTERNAL_RESULTS.csv` | 逐任务/方法完整 Acc、Macro-F1、Seed SD、最差 RX 与 G1–G5 |',
              '| `SOURCE_TRAINING_QUALIFICATION.csv` | 全部源 fit、逐类诊断、曲线与 G3 判定依据 |',
              '| `FAMILY_COVERAGE.csv` / `EXTERNAL_COMPLETION_CHECK.json` | 独立家族覆盖和机器验收状态 |',
              '| `NATIVE_REPRODUCTION.csv` / `NATIVE_REPRODUCTION_CAI.csv` | 原生重建辅助证据；发表分数不作硬门槛 |',
              '| `MODEL_COST_ACCOUNTING.csv` | 实际前向参数量与神经层 MAC；逐层排除项有说明 |',
              '| `INFERENCE_COSTS.csv` | RTX 4060 batch 1/128 延迟、吞吐和峰值显存 |',
              '| `HISTORICAL_WIFI_ACCEPTANCE_v3.csv` / `HISTORICAL_LORA_ACCEPTANCE_v3.csv` | 历史预测/归档权重复用资格与限制 |',
              '| `FINAL_ACCEPTANCE_CHECKLIST.csv` | 12 项整体实验验收 PASS/FAIL/PENDING 快照 |',
              '| `FINAL_EXTERNAL_AUDIT.zh-CN.md` | 中文执行摘要 |', '']
    for row in checklist.to_dict('records'):
        lines.append(f"- 验收项 `{row['item']}`：**{row['status']}** — {row['note']}。")
    lines += ['', '**科研验收当前未完成**：TMC 与 Federated 尚未达到五个独立且 G1–G5 合格家族；不能将源域未过审的 ASKNet cohort 或同一论文变体用于补数。所有结果和失败配置均保留。', '']

    output = HERE/'FINAL_EXTERNAL_RESULTS_DETAILED.zh-CN.md'
    output.write_text('\n'.join(lines), encoding='utf-8', newline='\n')
    print(str(output), 'rows=', sum(len(results[(results.dataset == d) & ((results.task == t) if t else True)]) for d, t in ordered))
    return output


if __name__ == '__main__':
    build()
