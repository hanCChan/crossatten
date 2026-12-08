"""Supersedes S61 name-counting without changing its sealed historical exports."""
from audit_common import *
from registry import identity
import pandas as pd
import numpy as np
import shutil

ENTRIES = ('TMC','TIFS22','Federated','ManyRx','ManySig')


def family_counts(rows):
    counts = {}
    for dataset in ENTRIES:
        counts[dataset] = len({row['method_family_id'] for row in rows if row['dataset']==dataset and row['external'] and row['applicable'] and all(row[gate] in ('PASS','PASS_ALTERNATE') for gate in ('G1','G2','G3','G4'))})
    return counts


def historical_rows():
    frame = pd.read_csv(ROOT/'research/s65_finalization/results/FINAL_STRONG_BASELINES.csv').fillna('')
    rows = []
    for record in frame.to_dict('records'):
        ids = identity(record['method'])
        if not ids['external']:
            continue
        rows.append(dict(dataset=record['dataset'], task=record['task'], method=record['method'], **ids, accuracy_pct=record['accuracy_pct'], macro_f1_pct=record['macro_f1_pct'], seed_SD_pp=record['SD_pp'], worst_RX_accuracy_pct=record['worst_unit_accuracy_pct'], historical_prediction_reuse=True, old_noncollapse_gate=bool(record['source_cohort_eligible']), applicable=not (record['dataset']=='Federated' and record['method']=='Ma-SingleRX'), G0='PASS', G1='PENDING', G2='PENDING', G3='PENDING', G4='PASS', evidence='research/s65_finalization/results/FINAL_STRONG_BASELINES.csv', qualification_note='Historical metric preserved; old chance+5pp source gate does not establish G1-G3. Original per-packet/curve audit remains required.'))
    return rows


def source_rows():
    rows = []
    frame = pd.read_csv(ROOT/'research/s61_convergence/evidence/BASELINE_REUSE_FITS.csv').fillna('')
    for record in frame.to_dict('records'):
        rows.append(dict(dataset=record['dataset'], method=record['method'], paper_id=identity(record['method'])['paper_id'], method_family_id=identity(record['method'])['method_family_id'], fold=record['fold'], seed=record['seed'], source_accuracy_pct=record['source_accuracy_pct'], source_macro_f1_pct='', dominant_fraction='', minimum_class_recall='', epochs_completed='', selected_epoch='', G3='PENDING', reason='Historical >chance+5 check only; native convergence and classifier quality need review', evidence=record['evidence_folder']))
    fed = pd.read_csv(ROOT/'research/s60_external/results/PER_FIT.csv').fillna('')
    for record in fed.to_dict('records'):
        rows.append(dict(dataset='Federated', method=record['arm'], paper_id=identity(record['arm'])['paper_id'], method_family_id=identity(record['arm'])['method_family_id'], fold=record['direction'], seed=record['seed'], source_accuracy_pct=record['source_accuracy_pct'], source_macro_f1_pct='', dominant_fraction='', minimum_class_recall='', epochs_completed='', selected_epoch=record['selected_epoch'], G3='FAIL' if record['source_collapse_flag'] is True else 'PENDING', reason='Single-source applicability and native convergence require audit; all directions retained', evidence='research/s60_external/results/PER_FIT.csv'))
    for path in sorted(RUNS.glob('*/result.json')):
        result = read(path)
        job, stats = result['job'], result['validation']
        for name,expected in result['sealed_sha256'].items():
            if digest(path.parent/name)!=expected:
                raise ValueError('Source fit artifact no longer matches its seal')
        snapshot=RESULTS/'source_fits'/job['id']
        snapshot.mkdir(parents=True,exist_ok=True)
        for name in ('config.json','result.json','history.csv','source_predictions.npz'):
            destination=snapshot/name
            if destination.exists():
                if digest(destination)!=digest(path.parent/name):
                    raise ValueError('Preserve source fit snapshot')
            else:
                shutil.copyfile(path.parent/name,destination)
        history = pd.read_csv(path.parent/'history.csv')
        columns = ['train_objective','native_validation_objective','lr'] if job['method']=='Ma-Siamese-NativeValidation' else ['train_objective','source_validation_objective','learning_rate']
        finite = np.isfinite(history[columns].to_numpy()).all()
        native_stop=result['stop_reason']=='NATIVE_PATIENCE' or (job['method'].startswith('Cai-') and result['stop_reason']=='NATIVE_FIXED100' and result['epochs_completed']==100)
        g3 = result['G3_diagnostic_pass'] and finite and native_stop
        if job['method'].startswith('Cai-'):
            for stage,expected in result['stage_result_sha256'].items():
                stage_result=path.parent/stage/'result.json'
                if digest(stage_result)!=expected:
                    raise ValueError('Cai teacher/student stage evidence changed')
                for name,checksum in read(stage_result)['sealed_sha256'].items():
                    stage_file=stage_result.parent/name
                    if digest(stage_file)!=checksum:
                        raise ValueError('Cai teacher/student stage seal differs')
                    if name!='model.pt':
                        destination=snapshot/stage/name
                        destination.parent.mkdir(parents=True,exist_ok=True)
                        if destination.exists() and digest(destination)!=checksum:
                            raise ValueError('Preserve Cai stage snapshot')
                        if not destination.exists():
                            shutil.copyfile(stage_file,destination)
                shutil.copyfile(stage_result,snapshot/stage/'result.json')
        rows.append(dict(dataset='Federated' if job['dataset'].startswith('Fed_') else job['dataset'], method=job['method'], paper_id=identity(job['method'])['paper_id'], method_family_id=identity(job['method'])['method_family_id'], fold=job['dataset'] if job['dataset'].startswith('Fed_') else job['fold'], seed=job['seed'], source_accuracy_pct=stats['accuracy_pct'], source_macro_f1_pct=stats['macro_f1_pct'], dominant_fraction=stats['dominant_fraction'], minimum_class_recall=stats['minimum_class_recall'], epochs_completed=result['epochs_completed'], selected_epoch=result['selected_epoch'], G3='PASS' if g3 else 'PENDING' if result['G3_diagnostic_pass'] else 'FAIL', reason='Native stopping budget and registered source classifier diagnostics passed' if g3 else 'Needs source convergence review; no target score used for this decision', evidence=str(path)))
    return rows


def new_rows(source):
    rows = []
    registration = read(REGISTRATION)
    all_jobs=registration['jobs'].copy()
    ma_registration=EVIDENCE/'MA_REPAIR_REGISTRATION.json'
    if ma_registration.exists():
        all_jobs.extend(dict(job,cohort='Ma-Siamese-NativeValidation_TIFS22') for job in read(ma_registration)['jobs'])
    cai_registration=EVIDENCE/'CAI_REGISTRATION.json'
    if cai_registration.exists():
        all_jobs.extend(job for job in read(cai_registration)['jobs'] if job['dataset'] in ENTRIES)
    source = pd.DataFrame(source)
    for cohort in dict.fromkeys(job['cohort'] for job in all_jobs):
        jobs = [job for job in all_jobs if job['cohort']==cohort]
        method = jobs[0]['method']
        dataset = 'Federated' if jobs[0]['dataset'].startswith('Fed_') else jobs[0]['dataset']
        folder = RESULTS/'predictions'/cohort
        marker = folder/'COMPLETE.json'
        if not marker.exists():
            continue
        record = read(marker)
        for name, expected in record['files_sha256'].items():
            if digest(folder/name) != expected:
                raise ValueError('Sealed target evidence differs')
        frame = pd.read_csv(folder/'PER_RX_METRICS.csv')
        completed = all((RUNS/job['id']/'result.json').exists() for job in jobs)
        source_group = source[(source.dataset==dataset)&(source.method==method)]
        g3 = completed and len(source_group)==len(jobs) and (source_group.G3=='PASS').all()
        native_record = EVIDENCE/'NATIVE_TIFS22_AUTHOR_VALIDATION.json'
        g2 = 'PASS_ALTERNATE' if method=='Shen-TIFS22-Triplet-CIS' and native_record.exists() and read(native_record)['status']=='PASS_ALTERNATE_AUTHOR_WEIGHT_EVIDENCE' else 'PENDING'
        for task, group in frame.groupby('task'):
            seeds = group.groupby('seed').accuracy_pct.mean()
            rx = group.groupby(['direction','fold','rx'], dropna=False).accuracy_pct.mean()
            rows.append(dict(dataset=dataset, task=task, method=method, **identity(method), accuracy_pct=float(group.accuracy_pct.mean()), macro_f1_pct=float(group.macro_f1_pct.mean()), seed_SD_pp=float(seeds.std(ddof=1)), worst_RX_accuracy_pct=float(rx.min()), historical_prediction_reuse=False, old_noncollapse_gate=False, applicable=True, G0='PASS', G1='PARTIAL' if method=='Ma-Siamese-NativeValidation' else 'PASS', G2=g2, G3='PASS' if g3 else 'FAIL' if (source_group.G3=='FAIL').any() else 'PENDING', G4='PASS', evidence=str(marker), qualification_note='All source seeds/directions sealed before historical target access; explicit native protocol differences disclosed. G2 pending is not waived.'))
    return rows


def export():
    RESULTS.mkdir(parents=True,exist_ok=True)
    sources = source_rows()
    write_csv(RESULTS/'SOURCE_TRAINING_QUALIFICATION.csv',sources)
    rows = historical_rows()+new_rows(sources)
    write_csv(RESULTS/'FINAL_EXTERNAL_RESULTS.csv', rows)
    strict = family_counts(rows)
    legacy = {dataset:len({row['method_family_id'] for row in rows if row['dataset']==dataset and row['historical_prediction_reuse'] and row['old_noncollapse_gate']}) for dataset in ENTRIES}
    coverage = [dict(dataset=dataset, legacy_family_upper_bound=legacy[dataset], G1_to_G4_qualified_families=strict[dataset], minimum_required=5, remaining=max(0,5-strict[dataset]), status='PASS' if strict[dataset]>=5 else 'PENDING') for dataset in ENTRIES]
    write_csv(RESULTS/'FAMILY_COVERAGE.csv',coverage)
    if not (RESULTS/'NATIVE_REPRODUCTION.csv').exists():
        write_csv(RESULTS/'NATIVE_REPRODUCTION.csv',[],fields=['paper_id','method_family_id','scenario','protocol','original_paper_accuracy_pct','reproduced_accuracy_pct','difference_pp','validation_type','limitation'])
    jobs = read(REGISTRATION)['jobs']
    completed = sum((RUNS/job['id']/'result.json').exists() for job in jobs)
    check = dict(status='COMPLETE' if all(count>=5 for count in strict.values()) else 'INCOMPLETE_EXTERNAL_QUALIFICATION', time=now(), minimum_independent_families_per_entry=5, qualified_family_counts=strict, historical_family_upper_bounds=legacy, registered_fits=len(jobs), completed_fits=completed, paper_registry='BASELINE_PAPER_REGISTRY.csv', G0_never_sufficient=True, old15percent_gate_never_sufficient=True, FAN_and_IBRFF_one_family=True, CE_and_DANN_one_family=True, original_project_datasets=5, final_main_table_original_datasets=4, final_main_table_evaluation_entries=5, OSU_new_HStem_fits=0, no_protected_RX_rerun=True, native_checkpoints_not_mixed_with_closed_set_source_results=True)
    ma=EVIDENCE/'MA_REPAIR_REGISTRATION.json'
    if ma.exists():
        ma_jobs=read(ma)['jobs']
        check.update(additional_Ma_source_repair_fits=3,Ma_source_repair_fits_complete=sum((RUNS/job['id']/'result.json').exists() for job in ma_jobs))
    cai=EVIDENCE/'CAI_REGISTRATION.json'
    if cai.exists():
        cai_jobs=read(cai)['jobs']
        check.update(additional_Cai_fits_registered=len(cai_jobs),Cai_fits_complete=sum((RUNS/job['id']/'result.json').exists() for job in cai_jobs),Cai_native_equalized_excluded_from_main_table=True,Cai_adapted_w0_fits_registered=sum(job['dataset'] in ENTRIES for job in cai_jobs))
        native=EVIDENCE/'CAI_NATIVE_REPRODUCTION.json'
        if native.exists():
            record=read(native)
            write_csv(RESULTS/'NATIVE_REPRODUCTION_CAI.csv',[dict(paper_id='cai_lcomm2025',method_family_id='cai_domain_invariant',scenario='R6:6',protocol='equalized ManySig; first day;200 packets/TX/RX; archive-order6:6 reconstruction',original_paper_accuracy_pct=92.5,reproduced_accuracy_pct=record['reproduced_RX_equal_accuracy_pct'],difference_pp=record['difference_pp'],validation_type='REPRESENTATIVE_RECONSTRUCTION_NOT_EXACT_MAPPING',limitation=record['limitation'])])
    write(RESULTS/'EXTERNAL_COMPLETION_CHECK.json', check)
    lines=['# S65+ 外部基线原生复现审计与补全','',f'状态：**{check["status"]}**。本地固定队列已完成 {completed}/{len(jobs)} 个 fit。','',
        'HStem、A2、FR、既有数据划分及历史结果冻结。旧资格仅表示未完全塌缩，不能证明强基线复现合格。历史指标原样披露；只有适用且 G1–G4 证据齐全的独立论文家族计数。', '',
        '| 评测条目 | 旧资格家族数上限 | 本轮 G1–G4 已确认 | 最低要求 | 状态 |', '|---|---:|---:|---:|---|']
    for row in coverage:
        lines.append(f"| {row['dataset']} | {row['legacy_family_upper_bound']} | {row['G1_to_G4_qualified_families']} | 5 | {row['status']} |")
    lines += ['', 'FAN/IB-RFF、Shen CE/DANN、Ma 各变体各按一个论文家族计数。最终五条目来自四个原始数据集；项目第五个原始数据集 OSU 的历史材料保留，本轮不新增 HStem 实验。', '',
        '## 已有实现核验', '',
        'Shen TIFS22 已独立实现 STFT256、hop128、round 裁剪、102×62 CIS、512 维 ResNet/L2、Triplet0.1、RMSprop 和 KNN15。前端直接对照作者 SciPy；网络及优化器直接对照 TensorFlow。详见 `evidence/ENGINEERING.json`。', '',
        '历史 S65“原生修复”仍使用128点前端且缩短训练，保留失败记录，不作为合格 TIFS22 原方法。新队列保持1000轮上限及20轮早停；不使用目标域选模。', '',
        '## 待完成审计', '',
        'Ma 的三个源验证种子为75.75%、10.00%、99.75%，完整cohort未通过；十场景评价保留全部三个种子。IB-RFF、ASKNet、WaveMLP 的完整历史训练和LoRa适配仍需审计。Cai 全文已取得，按等长特征分支及256维教师推导学生512维；两个损失均保留，官方逐输出及独立CORAL数值/梯度检查通过。先验证原生均衡6:6重建，再运行固定w0适配；作者精确物理RX/抽包映射未发布，原生重建不能冒充精确复现。ASA 尚未通过适用性审查。', '',
        '## 证据文件', '',
        '- `BASELINE_PAPER_REGISTRY.csv`：论文、DOI、仓库和固定提交。',
        '- `NATIVE_REPRODUCTION.csv`：原协议验证，未提取的发表值留空。',
        '- `SOURCE_TRAINING_QUALIFICATION.csv`：全部种子和源域资格。',
        '- `FINAL_EXTERNAL_RESULTS.csv`：历史与本轮结果及 G0–G4 状态。',
        '- `FAMILY_COVERAGE.csv` 与 `EXTERNAL_COMPLETION_CHECK.json`：独立家族覆盖及验收。', '',
        '**尚未达到每条目五个独立合格家族，不能宣布外部基线补全或科研验收完成。**','']
    (HERE/'FINAL_EXTERNAL_AUDIT.zh-CN.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(check,ensure_ascii=False),flush=True)
    return check


if __name__ == '__main__':
    export()
