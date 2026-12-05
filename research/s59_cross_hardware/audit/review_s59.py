"""Independent completion review from sealed artifacts; no training or IQ/model access."""
from pathlib import Path
from collections import defaultdict
from datetime import datetime
import csv,hashlib,json,subprocess,zipfile
import numpy as np
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
EXEC=Path('D:/crossatten/.execution-s59b')
RES=HERE/'results'
ARMS=('HStem-MHA','CM-LP-FR-MHA','Long-Patch-MHA','Shen-CE-common-band')
DIRS=('N210_to_RTL','RTL_to_N210')


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8')))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    reg=read(HERE/'evidence/S59_REGISTRATION.json')
    seal=read(HERE/'evidence/S59_ALL_FITS_SEAL.json')
    assert len(reg['jobs'])==len(seal['fits'])==24 and seal['registration_sha256']==sha(HERE/'evidence/S59_REGISTRATION.json')
    for name,h in reg['code_sha256'].items():assert sha(Path(name))==h,name
    fitmetrics=rows(RES/'S59_PER_FIT.csv');lookup={(r['direction'],r['arm'],int(r['seed'])):r for r in fitmetrics}
    tx=rows(RES/'S59_PER_TX.csv');cms=rows(RES/'S59_CONFUSION.csv')
    assert len(fitmetrics)==24 and len(tx)==240 and len(cms)==2400
    source=defaultdict(list);targetrows={};errors=defaultdict(int);selected=[]
    for job,record in zip(reg['jobs'],seal['fits'],strict=True):
        assert job==record['job'] and record['epochs_completed']==200 and record['updates']==5000
        folder=EXEC/'runs'/job['id']
        for name,h in record['sealed_sha256'].items():assert sha(folder/name)==h,(job['id'],name)
        assert read(folder/'result.json')==record
        h=rows(folder/'history.csv');assert [int(r['epoch']) for r in h]==list(range(1,201))
        best=min(h,key=lambda r:float(r['source_validation_CE']))
        assert int(best['epoch'])==record['selected_epoch']
        assert float(best['source_validation_CE'])==record['source_validation_CE']
        source[job['arm']].append(float(best['source_accuracy_pct']));selected.append(record['selected_epoch'])
        with np.load(RES/(job['id']+'.npz'),allow_pickle=False) as p:
            logits,y,pred,ids=[p[k] for k in ('logits','y','prediction','hdf_rows')]
            assert logits.shape==(3000,10) and np.isfinite(logits).all()
            assert np.array_equal(np.bincount(y,minlength=10),np.full(10,300))
            assert np.array_equal(logits.argmax(1),pred)
            key=(job['direction'],job['arm'],job['seed_label']);m=lookup[key]
            assert abs(float(m['accuracy_pct'])-100*accuracy_score(y,pred))<1e-10
            assert abs(float(m['macro_f1_pct'])-100*f1_score(y,pred,average='macro',zero_division=0))<1e-10
            errors[job['arm']]+=int((pred!=y).sum())
            observed=confusion_matrix(y,pred,labels=np.arange(10))
            stored=np.zeros((10,10),dtype=int);labels=[1,2,3,4,5,21,22,23,24,25];ix={v:i for i,v in enumerate(labels)}
            for r in cms:
                if (r['direction'],r['arm'],int(r['seed']))==key:
                    stored[ix[int(r['true_raw_label'])],ix[int(r['predicted_raw_label'])]]=int(r['count'])
            assert np.array_equal(stored,observed)
            for i,label in enumerate(labels):
                r=next(r for r in tx if (r['direction'],r['arm'],int(r['seed']),int(r['raw_tx_label']))==(*key,label))
                assert int(r['packets'])==300 and int(r['correct'])==int(observed[i,i])
            if job['direction'] in targetrows:assert np.array_equal(targetrows[job['direction']],ids)
            else:targetrows[job['direction']]=ids.copy()
    for d in DIRS:
        for seed in (201,202,203):
            hashes=[read(EXEC/'runs'/j['id']/'first_augmented_batch.json')['sha256'] for j in reg['jobs'] if j['direction']==d and j['seed_label']==seed]
            assert len(set(hashes))==1
    access=[json.loads(r) for r in (EXEC/'ACCESS.jsonl').read_text(encoding='utf-8').splitlines()]
    events=[r for r in access if r['stage'].startswith('target_IQ')]
    assert len(events)==2 and all(datetime.fromisoformat(r['time'])>=datetime.fromisoformat(seal['sealed_at']) for r in events)
    evaluation=read(RES/'S59_EVALUATION_SEAL.json')
    for name,h in evaluation['files_sha256'].items():assert sha(RES/name)==h
    prediction_count=sum(1 for _ in (RES/'S59_PREDICTIONS.csv').open(encoding='utf-8'))-1
    assert prediction_count==72000
    package=Path('D:/crossatten/outputs/S59_CROSS_HARDWARE_RESULTS.zip')
    expected=package.with_suffix('.zip.sha256').read_text().split()[0]
    assert sha(package)==expected
    with zipfile.ZipFile(package) as z:
        manifest=json.loads(z.read('DELIVERY.json'));assert manifest['remote_verified']
        for name,h in manifest['files_sha256'].items():assert hashlib.sha256(z.read(name)).hexdigest()==h,name
        weight_count=sum(name.endswith('/model.pt') and name.startswith('fits/') for name in z.namelist())
        assert weight_count==24
        members=len(z.namelist())
    fixed=subprocess.check_output(['git','diff','d199a1a6fa040a3a4a7c8c486d2a15d7ebf9b935','--name-only','--',
        'research/s58_shen_a2','publication/tifs_hstem'],cwd=ROOT,text=True).strip()
    assert not fixed
    summary=rows(RES/'S59_SUMMARY.csv');paired=rows(RES/'S59_PAIRED_GAINS.csv');cost=rows(RES/'S59_COSTS.csv')
    details={}
    for arm in ARMS:
        details[arm]={'source_selected_validation_accuracy_mean_pct':float(np.mean(source[arm])),
            'source_selected_validation_accuracy_min_pct':min(source[arm]),'source_selected_validation_accuracy_max_pct':max(source[arm]),
            'target_errors_across_18000_decisions':errors[arm]}
    result={'status':'PASS','verified_at':datetime.now().astimezone().isoformat(),'fits':24,'epochs_total':4800,
        'formal_updates':120000,'unique_target_packets':6000,'prediction_decisions':72000,
        'independent_npz_metric_recomputations':24,'independent_confusion_recomputations':24,
        'per_TX_rows_verified':240,'all_selected_checkpoints_minimum_source_CE':True,
        'paired_first_augmented_batches_match_all_four_arms':True,
        'target_model_access_events_after_all24_seal':True,'package_sha256':expected,
        'package_members':members,'packaged_checkpoints':weight_count,
        'S58_and_manuscript_unchanged':True,'source_and_error_details':details}
    (HERE/'audit/S59_COMPLETION_VERIFICATION.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# S59-B 独立复核与完整结果汇报','',
        '2026-12-05 21:14流程完成。独立复核通过：24组×200轮、120,000次正式更新；24份预测NPZ重新计算Accuracy、Macro-F1及混淆矩阵，与已报告值一致。',
        '24组选中checkpoint均为最早最小干净源验证CE；所有配对首增强batch一致；访问日志显示目标模型读取在全部权重封存后。原始结果和冻结实现未修改。','',
        '## 整体结果','',
        '|方向|方法|Accuracy均值%|种子SD pp|Macro-F1均值%|Macro-F1种子SD pp|',
        '|---|---|---:|---:|---:|---:|']
    for r in summary:lines.append('|'+ '|'.join([r['direction'],r['arm'],*(f'{float(r[k]):.3f}' for k in ('accuracy_mean_pct','accuracy_seed_sd_pp','macro_f1_mean_pct','macro_f1_seed_sd_pp'))])+'|')
    lines+=['','## 全部24组目标结果','',
        '每格为 Accuracy% / Macro-F1%。每组3,000包、每TX300包。','',
        '|方向|种子|HStem|FR|Long-Patch|Shen-CE|','|---|---:|---:|---:|---:|---:|']
    for d in DIRS:
        for seed in (201,202,203):
            cells=[f"{float(lookup[d,a,seed]['accuracy_pct']):.3f} / {float(lookup[d,a,seed]['macro_f1_pct']):.3f}" for a in ARMS]
            lines.append('|'+ '|'.join([d,str(seed),*cells])+'|')
    lines+=['','## 配对增益及不确定性','',
        '|方向|HStem相对|seed201 pp|seed202 pp|seed203 pp|平均pp|配对种子SD pp|描述性95%bootstrap区间pp|',
        '|---|---|---:|---:|---:|---:|---:|---|']
    for r in paired:
        cells=[r['direction'],r['comparator'],*(f'{float(r[k]):+.3f}' for k in ('gain_s201_pp','gain_s202_pp','gain_s203_pp','mean_gain_pp')),
               f"{float(r['seed_sd_pp']):.3f}",f"[{float(r['descriptive_seed_bootstrap_low_pp']):+.3f}, {float(r['descriptive_seed_bootstrap_high_pp']):+.3f}]"]
        lines.append('|'+ '|'.join(cells)+'|')
    lines+=['','只有3个配对种子标签；区间条件于两台固定RX及当前协议，仅描述拟合波动，不是新接收机总体显著性保证。HStem对FR、LP均6/6配对领先；对Shen-CE为5/6，其中RTL→N210 seed203低0.600 pp。','']
    for d in DIRS:
        lines+=['## '+d+'：逐TX平均召回率','',
            '每格均为3个种子的平均，单位%。原标签按发布文件保存，不视作跨论文全局物理设备编号。','',
            '|原标签|HStem|FR|Long-Patch|Shen-CE|','|---:|---:|---:|---:|---:|']
        for label in [1,2,3,4,5,21,22,23,24,25]:
            averages=[np.mean([float(r['accuracy_pct']) for r in tx if r['direction']==d and r['arm']==arm and int(r['raw_tx_label'])==label]) for arm in ARMS]
            lines.append('|'+ '|'.join([str(label),*(f'{v:.3f}' for v in averages)])+'|')
    lines+=['','HStem并非逐TX全部领先。两个方向均只有9/10个TX的平均召回率高于FR，例外分别为N210→RTL标签22及RTL→N210标签23。标签2在两方向均低于LP和Shen-CE，标签5仍是困难设备；不能用均值掩盖这些结果。','',
        '## 参数与实测成本','',
        '|方法|Batch|参数|计入MAC/包|p50批ms|p95批ms|包/秒|PyTorch峰值MiB|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in cost:lines.append('|'+ '|'.join([r['arm'],r['batch'],f"{int(r['parameters']):,}",f"{int(r['counted_total_macs']):,}",*(f'{float(r[k]):.3f}' for k in ('p50_batch_ms','p95_batch_ms','packets_per_second','torch_peak_allocated_mib'))])+'|')
    lines+=['','MAC包括Conv/Linear与显式注意力矩阵，排除FFT、归一化、激活等；HStem与FR的Tokenizer卷积MAC同为42,467,328、计入的全模型MAC同为95,027,840。测时为GPU驻留IQ的同步wall-time模型前向，含前处理但不含主机传输；吞吐基于均值而p50为中位数，因此不能用二者强求完全互为倒数。','',
        'HStem相对FR：B128吞吐2.064倍、峰值分配显存低54.754%；相对Shen-CE：参数少99.006%。HStem不在所有成本指标最优：LP的B128更快，Shen-CE的B1中位延迟和B128峰值显存更低。','',
        '## 源域证据与科学结论','',
        '|方法|选中checkpoint的源验证平均Accuracy%|目标双方向平均Accuracy%|目标错误决策/18,000|',
        '|---|---:|---:|---:|']
    for a in ARMS:
        target=float(next(r['accuracy_mean_pct'] for r in summary if r['direction']=='both_directions_equal' and r['arm']==a))
        lines.append(f'|{a}|{np.mean(source[a]):.3f}|{target:.3f}|{errors[a]}|')
    lines+=['','HStem在源验证上已领先FR约9.792 pp，而目标领先10.200 pp。这支持相同数据、A2和有限优化/卷积预算下更好的TX判别学习；不能把全部差值解释为纯跨RX不变性收益。FR/LP完整完成200轮，未跳过训练或补种子，但其源验证较低，应保留优化/学习难度影响；没有证明它们在任意更长预算下仍低同样幅度。',
        'HStem源验证平均93.583%，低于Shen-CE的95.000%，而目标均值更高；这是本协议下有价值的泛化表现，仍需结合单个配对与逐TX反例一起陈述。',
        '本轮没有HStem+A对照，不支持单独量化A2贡献。A2本轮固定在全部四臂中，当前主证据是受控结构比较。仅2台RX、源验证非独立RX、无事件时间戳；同一Shen研究团队及跨论文板卡复用未知，不能称独立团队验证或严格事件隔离。','',
        '## 交付与校验','',
        '原始完整包：`D:/crossatten/outputs/S59_CROSS_HARDWARE_RESULTS.zip`，317,239,410字节。',
        'SHA-256：`'+expected+'`。逐成员SHA核验通过，包含24份所选权重、预测、日志、协议、中文报告及代码。',
        '原始结果提交：`81a6bc2c2308fb98fab65ff75d22bb1faffa7722`；代码、登记、结果和预测在GitHub，权重位于本地结果包，未描述成已公开上传。',
        '复核只读封存产物和预测，不重新训练、不改变种子、不重新选择checkpoint、不读取原始目标IQ。S58与主稿相对基础提交保持不变。']
    (HERE/'audit/S59_COMPLETION_REVIEW.zh-CN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':main()
