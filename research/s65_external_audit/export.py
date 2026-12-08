"""Supersedes S61 name-counting without changing its sealed historical exports."""
from audit_common import *
from registry import identity
from acceptance_policy import ACCEPTED,POLICY,create as create_policy
from unified_review import apply as apply_unified_policy
import pandas as pd
import numpy as np
import shutil

ENTRIES = ('TMC','TIFS22','Federated','ManyRx','ManySig')


def family_counts(rows):
    counts = {}
    for dataset in ENTRIES:
        counts[dataset] = len({row['method_family_id'] for row in rows if row['dataset']==dataset and row['external'] and row['applicable'] and all(row.get(gate,'PENDING') in ACCEPTED for gate in ('G1','G2','G3','G4','G5'))})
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
                destination=snapshot/stage/'result.json'
                if destination.exists() and digest(destination)!=expected:
                    raise ValueError('Preserve completed Cai stage result')
                if not destination.exists():
                    shutil.copyfile(stage_result,destination)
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
    wifi_registration=EVIDENCE/'WIFI_REPAIR_REGISTRATION.json'
    if wifi_registration.exists():
        all_jobs.extend(read(wifi_registration)['jobs'])
    supplement=EVIDENCE/'LORA_SUPPLEMENT_REGISTRATION.json'
    if supplement.exists():
        all_jobs.extend(read(supplement)['jobs'])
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
        if dataset=='TIFS22':
            frame['task']='Channel' # preserve scene-level originals; compare the same ten-scene average
        elif dataset=='TMC':
            frame['task']='CR' # Dev is the historical held-out receiver role
        completed = all((RUNS/job['id']/'result.json').exists() for job in jobs)
        source_group = source[(source.dataset==dataset)&(source.method==method)]
        g3 = completed and len(source_group)==len(jobs) and (source_group.G3=='PASS').all()
        native_record = EVIDENCE/'NATIVE_TIFS22_AUTHOR_VALIDATION.json'
        g2 = 'PASS_ALTERNATE' if method=='Shen-TIFS22-Triplet-CIS' and native_record.exists() and read(native_record)['status']=='PASS_ALTERNATE_AUTHOR_WEIGHT_EVIDENCE' else 'PENDING'
        for task, group in frame.groupby('task'):
            seeds = group.groupby('seed').accuracy_pct.mean()
            rx = group.groupby(['direction','fold','rx'], dropna=False).accuracy_pct.mean()
            if dataset=='TIFS22':
                rx=group.groupby('dataset').accuracy_pct.mean() # ten channel scenes share one physical RX
            rows.append(dict(dataset=dataset, task=task, method=method, **identity(method), accuracy_pct=float(group.accuracy_pct.mean()), macro_f1_pct=float(group.macro_f1_pct.mean()), seed_SD_pp=float(seeds.std(ddof=1)), worst_RX_accuracy_pct=float(rx.min()), historical_prediction_reuse=False, old_noncollapse_gate=False, applicable=True, G0='PASS', G1='PARTIAL' if method=='Ma-Siamese-NativeValidation' else 'PASS', G2=g2, G3='PASS' if g3 else 'FAIL' if (source_group.G3=='FAIL').any() else 'PENDING', G4='PASS', evidence=str(marker), qualification_note='All source seeds/directions sealed before historical target access; core method and necessary adaptations reviewed under G1-G5, independently of published-score matching.'))
    return rows


def export():
    create_policy()
    RESULTS.mkdir(parents=True,exist_ok=True)
    sources = source_rows()
    rows = historical_rows()+new_rows(sources)
    rows,sources=apply_unified_policy(rows,sources)
    write_csv(RESULTS/'SOURCE_TRAINING_QUALIFICATION.csv',sources)
    write_csv(RESULTS/'FINAL_EXTERNAL_RESULTS.csv', rows)
    strict = family_counts(rows)
    legacy = {dataset:len({row['method_family_id'] for row in rows if row['dataset']==dataset and row['historical_prediction_reuse'] and row['old_noncollapse_gate']}) for dataset in ENTRIES}
    coverage = [dict(dataset=dataset, legacy_family_upper_bound=legacy[dataset], G1_to_G5_qualified_families=strict[dataset], minimum_required=5, remaining=max(0,5-strict[dataset]), status='PASS' if strict[dataset]>=5 else 'PENDING') for dataset in ENTRIES]
    write_csv(RESULTS/'FAMILY_COVERAGE.csv',coverage)
    if not (RESULTS/'NATIVE_REPRODUCTION.csv').exists():
        write_csv(RESULTS/'NATIVE_REPRODUCTION.csv',[],fields=['paper_id','method_family_id','scenario','protocol','original_paper_accuracy_pct','reproduced_accuracy_pct','difference_pp','validation_type','limitation'])
    jobs = read(REGISTRATION)['jobs']
    completed = sum((RUNS/job['id']/'result.json').exists() for job in jobs)
    check = dict(status='COMPLETE' if all(count>=5 for count in strict.values()) else 'INCOMPLETE_EXTERNAL_QUALIFICATION', time=now(),acceptance_policy_version=3,acceptance_policy_sha256=digest(POLICY),gates='G1 applicability; G2 implementation; G3 training; G4 fairness; G5 reproducibility',published_accuracy_required=False,minimum_independent_families_per_entry=5, qualified_family_counts=strict, historical_family_upper_bounds=legacy, registered_fits=len(jobs), completed_fits=completed, paper_registry='BASELINE_PAPER_REGISTRY.csv', old15percent_gate_never_sufficient=True,universal80_90_source_thresholds_are_acceptance_gates=False,FAN_and_IBRFF_one_family=True, CE_and_DANN_one_family=True, original_project_datasets=5, final_main_table_original_datasets=4, final_main_table_evaluation_entries=5, OSU_new_HStem_fits=0, no_protected_RX_rerun=True, native_checkpoints_not_mixed_with_closed_set_source_results=True)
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
            check['Cai_native_equalized_reconstruction_accuracy_pct']=record['reproduced_RX_equal_accuracy_pct']
            check['Cai_native_difference_from_published_pp']=record['difference_pp']
            check['Cai_G2']='PASS_WITH_DISCLOSED_ADAPTATION'
            check['Cai_native_score_difference']='AUXILIARY_DIAGNOSTIC_DOES_NOT_BLOCK_UNIFIED_COMPARISON'
    historical_audit=EVIDENCE/'HISTORICAL_WIFI_ARTIFACT_AUDIT.json'
    if historical_audit.exists():
        groups=read(historical_audit)['groups']
        check['historical_WiSig_fit_artifacts_checked']=sum(row['historical_fit_variants'] for row in groups)
        check['historical_WiSig_local_checkpoint_not_found']=sum(row['historical_fit_variants']-row['local_checkpoints_found'] for row in groups)
    wifi=EVIDENCE/'WIFI_REPAIR_REGISTRATION.json'
    if wifi.exists():
        wifi_jobs=read(wifi)['jobs']
        check['official_WiSig_weight_restoration_fits_registered']=len(wifi_jobs)
        check['official_WiSig_weight_restoration_fits_complete']=sum((RUNS/job['id']/'result.json').exists() for job in wifi_jobs)
        check['unconditional_WiSig_weight_restoration_cancelled']=(EVIDENCE/'WIFI_WEIGHT_RESTORATION_SCOPE_CORRECTION.json').exists()
    probe=RESULTS/'FCN_SOURCE_LR_PROBE.csv'
    if probe.exists():
        check['FCN_diagnostic_probes_complete']=len(pd.read_csv(probe))
        check['FCN_diagnostic_probes_counted_as_qualified_fits']=0
    supplement=EVIDENCE/'LORA_SUPPLEMENT_REGISTRATION.json'
    if supplement.exists():
        supplement_jobs=read(supplement)['jobs']
        check['missing_family_LoRa_fits_registered']=len(supplement_jobs)
        check['missing_family_LoRa_fits_complete']=sum((RUNS/job['id']/'result.json').exists() for job in supplement_jobs)
    write(RESULTS/'EXTERNAL_COMPLETION_CHECK.json', check)
    protected=EVIDENCE/'FROZEN_REUSE_VERIFICATION.json'
    checklist=[
        ('data_integrity','PASS' if (EVIDENCE/'HISTORICAL_LORA_REUSE_REVIEW_v3.json').exists() else 'PENDING','Frozen manifests and original source/target provenance verified for reviewed cohorts; pending new fits remain in the coverage ledger','evidence/HISTORICAL_LORA_REUSE_REVIEW_v3.json; evidence/HISTORICAL_WIFI_REUSE_REVIEW_v3.json'),
        ('data_isolation','PASS','New source train/validation IDs checked disjoint; every new target cohort requires a complete source seal','data.py; cai_data.py; evidence/seals'),
        ('baseline_implementation','PASS_WITH_DISCLOSED_ADAPTATION','Core cross-framework/loss/operator checks and necessary unified-protocol adaptations documented; no published-accuracy gate','evidence/ENGINEERING.json; evidence/CAI_IMPLEMENTATION_CHECK.json; IMPLEMENTATION_DIFF.md'),
        ('source_training','PASS' if all(value>=5 for value in strict.values()) else 'PENDING','Qualifying methods require reviewed source training; finite-budget failed candidates remain disclosed and never use a best seed to replace a full cohort','results/SOURCE_TRAINING_QUALIFICATION.csv'),
        ('fair_comparison','PASS' if (EVIDENCE/'HISTORICAL_LORA_REUSE_REVIEW_v3.json').exists() else 'PENDING','Historical targets/ordered label ledgers and available packet rows verified; native equalized Cai stays separate from fixed w0','IMPLEMENTATION_DIFF.md; results/FINAL_EXTERNAL_RESULTS.csv'),
        ('weight_completeness','PASS_WITH_ARCHIVE_LIMITATION' if (EVIDENCE/'HISTORICAL_WIFI_REUSE_REVIEW_v3.json').exists() and read(EVIDENCE/'HISTORICAL_WIFI_REUSE_REVIEW_v3.json')['all_G5_trusted'] else 'PENDING','Available weights archived; trusted historical configs/logs/predictions retained with missing weights disclosed. Missing weights alone do not require refits.','results/HISTORICAL_WIFI_ACCEPTANCE_v3.csv'),
        ('metrics','PASS' if (EVIDENCE/'HISTORICAL_LORA_REUSE_REVIEW_v3.json').exists() else 'PENDING','Fixed-class metrics recomputed from preserved WiSig scores, sealed LoRa logits and new predictions; all failed seeds retained','results/HISTORICAL_LORA_RECOMPUTED_METRICS.csv; results/HISTORICAL_WIFI_RECOMPUTED_METRICS.csv; results/predictions'),
        ('model_metadata','PENDING','Actual forward counts for new native models; all historical model metadata not yet fully audited','results/MODEL_COST_ACCOUNTING.csv'),
        ('inference_cost','PENDING','Wait for training workers to exit before identical-device inference measurement','benchmark.py'),
        ('independent_families','PASS' if all(value>=5 for value in strict.values()) else 'FAIL','Five independent qualified paper families required in every entry','results/FAMILY_COVERAGE.csv'),
        ('protected_confirmation','PASS' if protected.exists() and read(protected)['status']=='PASS' else 'PENDING','Reuse and hash-verify the already completed confirmation; no protected IQ reread','evidence/FROZEN_REUSE_VERIFICATION.json'),
        ('reproducibility_archive','PENDING','Task code/results pushed; complete local execution archive and upload follow worker completion','finish_run.py; evidence/GITHUB_PUSH_STATUS.json'),
    ]
    write_csv(RESULTS/'FINAL_ACCEPTANCE_CHECKLIST.csv',[dict(item=item,status=state,note=note,evidence=evidence,snapshot='IN_PROGRESS_NOT_FINAL_ACCEPTANCE') for item,state,note,evidence in checklist])
    lines=['# S65+ 外部基线原生复现审计与补全','',f'状态：**{check["status"]}**。本地固定队列已完成 {completed}/{len(jobs)} 个 fit。','',
        'HStem、A2、FR、既有划分及历史结果冻结。采用最新用户规定的G1适用性、G2实现正确性、G3训练充分性、G4公平评价、G5可复现性。原论文分数及原协议重建均为辅助参考，不作硬性门槛；可信历史预测/配置/曲线可以在披露权重缺失后复用。', '',
        '| 评测条目 | 旧资格家族数上限 | 本轮 G1–G5 已确认 | 最低要求 | 状态 |', '|---|---:|---:|---:|---|']
    for row in coverage:
        lines.append(f"| {row['dataset']} | {row['legacy_family_upper_bound']} | {row['G1_to_G5_qualified_families']} | 5 | {row['status']} |")
    if 'Cai_native_equalized_reconstruction_accuracy_pct' in check:
        unified_cai_done = sum((RUNS/job['id']/'result.json').exists() for job in cai_jobs if job['dataset'] in ENTRIES)
        cai_state = '已完成并纳入统一协议验收' if unified_cai_done == 24 else '继续执行'
        lines += ['',f"Cai原生均衡6:6重建：{check['Cai_native_equalized_reconstruction_accuracy_pct']:.3f}%，相对发表92.5%为{check['Cai_native_difference_from_published_pp']:.3f}pp。此差异仅作辅助诊断，不作为G2实现正确性或统一协议资格的阻塞条件。512/256维MSE蒸馏与CORAL核验继续有效。固定w0适配已完成{unified_cai_done}/24个fit，{cai_state}；原生均衡结果单列Published/Native Reference。"]
    if historical_audit.exists():
        lines += ['',f"历史WiSig审计覆盖{check['historical_WiSig_fit_artifacts_checked']}个fit配置：均有有限数值的训练曲线和CR/CRD预测，已从归档分数重算统一类别Macro-F1与混淆矩阵。在记录路径和本机对应目录中，有{check['historical_WiSig_local_checkpoint_not_found']}个fit未找到训练权重，不能将历史分数或作者预训练权重冒充这些已训练模型的完整封存材料。"]
    if probe.exists():
        lines += ['', 'FCN源域短诊断共6次（3种子×学习率0.001/0.0001，各5轮），六次源验证均为10%。降低学习率尚未解除失败，不能据此宣称已修复，也未按此配置盲目重跑完整cohort。短诊断不计入合格fit。']
    if wifi.exists():
        lines += ['',f"仅因历史权重缺失而启动的48次WiSig恢复队列已按最新用户要求停止；已完成{check['official_WiSig_weight_restoration_fits_complete']}次及未完成检查点保留，不拼接替换历史完整cohort。历史WaveMLP ManySig J5/K32是明确披露的适配，不能仅因论文采用J4/K16就判定方法无效或强制重训。"]
    ma_history = [row for row in rows if row['dataset']=='TIFS22' and row['method']=='Ma-Spec-Siamese']
    ma_current = [row for row in rows if row['dataset']=='TIFS22' and row['method']=='Ma-Siamese-NativeValidation']
    if ma_history and ma_current:
        lines += ['',f"Ma来源已分开核验：S61完整160轮修复队列的十场景均值为{ma_history[0]['accuracy_pct']:.3f}%，本轮原生验证选模队列为{ma_current[0]['accuracy_pct']:.3f}%。旧S53独立记录保留为Ma-Spec-Siamese-S53。三组结果不拼接种子，也不按目标分数择优替换。"]
    lines += ['', 'FAN/IB-RFF、Shen CE/DANN、Ma 各变体各按一个论文家族计数。最终五条目来自四个原始数据集；项目第五个原始数据集 OSU 的历史材料保留，本轮不新增 HStem 实验。', '',
        '## 已有实现核验', '',
        'Shen TIFS22 已独立实现 STFT256、hop128、round 裁剪、102×62 CIS、512 维 ResNet/L2、Triplet0.1、RMSprop 和 KNN15。前端直接对照作者 SciPy；网络及优化器直接对照 TensorFlow。详见 `evidence/ENGINEERING.json`。', '',
        '历史 S65“原生修复”仍使用128点前端且缩短训练，保留失败记录，不作为合格 TIFS22 原方法。新队列保持1000轮上限及20轮早停；不使用目标域选模。', '',
        '## 待完成审计', '',
        f"本轮Ma原生验证队列的三个源验证种子为75.75%、10.00%、99.75%，该完整cohort未通过；十场景评价保留全部三个种子，有限修复停止。历史WiSig已复核96个fit；历史LoRa已复核{read(EVIDENCE/'HISTORICAL_LORA_REUSE_REVIEW_v3.json')['fits'] if (EVIDENCE/'HISTORICAL_LORA_REUSE_REVIEW_v3.json').exists() else 0}个源fit。LoRa补充队列已完成{check.get('missing_family_LoRa_fits_complete',0)}/{check.get('missing_family_LoRa_fits_registered',0)}个fit。作者精确物理RX/抽包映射未发布，原生均衡重建只作辅助；不追逐发表分数，不重开保护RX。ASA不作为本轮凑数方法。", '',
        '## 证据文件', '',
        '- `BASELINE_PAPER_REGISTRY.csv`：论文、DOI、仓库和固定提交。',
        '- `NATIVE_REPRODUCTION.csv`：原协议验证，未提取的发表值留空。',
        '- `SOURCE_TRAINING_QUALIFICATION.csv`：全部种子和源域资格。',
        '- `FINAL_EXTERNAL_RESULTS.csv`：历史与本轮结果及G1–G5状态；旧口径保留在legacy字段。',
        '- `FAMILY_COVERAGE.csv` 与 `EXTERNAL_COMPLETION_CHECK.json`：独立家族覆盖及验收。', '',
        '**尚未达到每条目五个独立合格家族，不能宣布外部基线补全或科研验收完成。**','']
    (HERE/'FINAL_EXTERNAL_AUDIT.zh-CN.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(check,ensure_ascii=False),flush=True)
    return check


if __name__ == '__main__':
    export()
