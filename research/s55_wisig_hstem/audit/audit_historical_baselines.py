"""Audit existing WiSig results without loading IQ or predicting current targets."""
from pathlib import Path
from hashlib import file_digest
import csv,json,math
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
OUT=HERE/'audit'

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def digest(path):
    with Path(path).open('rb') as f:return file_digest(f,'sha256').hexdigest()

def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def main():
    OUT.mkdir(exist_ok=True)
    data=read(HERE/'evidence/S55_DATA_FREEZE.json')
    reg=read(HERE/'evidence/S55_REGISTRATION.json')
    historical=read(ROOT/'06-paper-validation/decision_wifi.json')
    files={};rows=[];configs=[];checks=[]
    def bind(p):
        files[p.relative_to(ROOT).as_posix()]=digest(p)
    for rel in ('06-paper-validation/decision_wifi.json','06-paper-validation/arms.json',
                'lib/xa/paper_train.py','lib/xa/wisig.py','10-tifs-validation/training.py',
                '10-tifs-validation/ASKNET_FAIR_REPRODUCTION.md'):
        bind(ROOT/rel)
    for dataset in ('ManyRx','ManySig'):
        frozen=data['datasets'][dataset]
        old=read(ROOT/f'05-wisig/out/05-1-{dataset}-manifest.json')
        assert old['source_sha256']==frozen['source_sha256']
        assert old['counts']==frozen['counts']
        assert old['tx_list']==frozen['tx_names']
        assert old['capture_dates']==frozen['dates']
        bind(ROOT/f'05-wisig/out/05-1-{dataset}-manifest.json')
        for fold in range(4):
            split=data['splits'][f'{dataset}_f{fold}_s7101']
            choices=historical['choices'][f'{dataset}:{fold}']
            for method,key in (('FAN','fan'),('IB-RFF','ib'),('WaveMLP','wave'),('ASKNet',None)):
                for seed in (2023,2024,2025):
                    if method=='ASKNet':
                        p=ROOT/f'10-tifs-validation/runs/ask/{dataset}__f{fold}__all__s{seed}__ask__packet'
                        c=read(p/'config.json');fit=read(p/'metrics.json');result=read(p/'target_metrics.json')
                        roles=c['roles'];assert c['train_packets']==split['train_packets']
                        assert c['val_packets']==split['validation_packets']
                        recipe='official Adam0.001/wd0/b128; Plateau; early-stop10; max200'
                        epochs=int(fit['stop_epoch']);initial_epochs=0;params=int(c['params'])
                        bind(p/'target_metrics.json')
                    else:
                        arm=choices[key];p=ROOT/f'06-paper-validation/runs/final/{arm}__f{fold}__s{seed}'
                        c=read(p/'config.json');fit=result=read(p/'metrics.json');roles=c['roles']
                        assert c['stage']=='final' and c['seed']==seed and c['fold']==fold
                        assert roles['fit_rx']==split['source_rx'] and roles['internal_val_rx']==[]
                        assert roles['source_days']==[1,2]
                        recipe=json.dumps(c['recipe'],sort_keys=True)
                        epochs=int(fit['stop_epoch']);params=int(fit['params']);initial_epochs=0
                        if method=='IB-RFF':
                            initarm=historical['fan_init'][f'{dataset}:{fold}']
                            initp=ROOT/f'06-paper-validation/runs/final/{initarm}__f{fold}__s{seed}/metrics.json'
                            init=read(initp);initial_epochs=int(init['stop_epoch']);bind(initp)
                            assert c['init'] is not None and initarm in c['init']['path']
                    assert roles['source']==split['source_rx'] and roles['target']==split['target_rx']
                    for name in ('config.json','metrics.json'):bind(p/name)
                    steps=math.ceil(split['train_packets']/128)
                    configs.append(dict(dataset=dataset,method=method,fold=fold,seed=seed,
                        historical_run=p.relative_to(ROOT).as_posix(),parameters=params,
                        training_packets=split['train_packets'],validation_packets=split['validation_packets'],
                        fit_epochs=epochs,initial_FAN_epochs=initial_epochs,
                        updates=(epochs+initial_epochs)*steps,recipe=recipe,
                        source_split_identical_to_S55=False,matched_training_budget=False))
                    for task,days in (('CR',(1,2)),('CRD',(3,4))):
                        selected=result['selected'][task]
                        assert set(selected['per_rx'])==set(split['target_rx'])
                        for rx,e in selected['per_rx'].items():
                            cm=np.asarray(e['confusion'],dtype=np.int64)
                            nclasses=len(frozen['tx_names']);assert cm.shape==(nclasses,nclasses)
                            counts=np.asarray([sum(frozen['counts'][rx][str(d)][y] for d in days) for y in range(nclasses)])
                            assert np.array_equal(cm.sum(1),counts)
                            assert cm.sum()==e['total'] and cm.trace()==e['correct']
                            acc=100*cm.trace()/cm.sum()
                            assert abs(acc-100*e['acc'])<1e-8
                            rows.append(dict(dataset=dataset,method=method,fold=fold,seed=seed,task=task,rx=rx,
                                packets=int(cm.sum()),accuracy_pct=float(acc),macro_f1_pct=100*e['macro_f1']))
                        checks.append(dict(dataset=dataset,method=method,fold=fold,seed=seed,task=task,
                            raw_archive_counts_dates_TX_and_RX_roles_match=True,
                            target_confusion_class_denominators_match_S55=True,
                            independently_retrained_in_S55=False))
    frame=pd.DataFrame(rows)
    rx=frame.groupby(['dataset','method','task','fold','rx'],as_index=False)[['accuracy_pct','macro_f1_pct']].mean()
    summary=[]
    oldframes=pd.read_csv(ROOT/'06-paper-validation/summary/paper/receiver_metrics.csv')
    ask=pd.read_csv(ROOT/'10-tifs-validation/final_receiver_metrics.csv')
    for (d,m,t),f in rx.groupby(['dataset','method','task']):
        if m=='ASKNet':
            ref=ask[(ask.dataset==d)&(ask.model=='S10_ask')&(ask.task==t)]
            ref=ref.groupby('rx',as_index=False)[['accuracy_pct','macro_f1_pct']].mean()
            value='accuracy_pct'
        else:
            ref=oldframes[(oldframes.dataset==d)&(oldframes.model==('FAN_source_selected' if m=='FAN' else m))&(oldframes.task==t)]
            value='seed_mean_accuracy_pct'
        aligned=f.set_index('rx').accuracy_pct-ref.set_index('rx')[value]
        assert len(aligned)==(32 if d=='ManyRx' else 12) and aligned.notna().all() and aligned.abs().max()<1e-8
        runs=frame[(frame.dataset==d)&(frame.method==m)&(frame.task==t)]
        seedmean=runs.groupby('seed').accuracy_pct.mean()
        weights=runs.packets.to_numpy()
        summary.append(dict(dataset=d,method=m,task=t,receivers=len(f),seeds=3,
            rx_equal_accuracy_pct=float(f.accuracy_pct.mean()),rx_equal_macro_f1_pct=float(f.macro_f1_pct.mean()),
            packet_equal_accuracy_pct=float(np.average(runs.accuracy_pct,weights=weights)),
            worst_seed_averaged_rx_pct=float(f.accuracy_pct.min()),seed_sd_pp=float(seedmean.std(ddof=1)),
            classification='historical native method reference; separate table, unpaired training seeds'))
    frame.to_csv(OUT/'S55_HISTORICAL_RX_METRICS.csv',index=False)
    pd.DataFrame(summary).to_csv(OUT/'S55_HISTORICAL_SUMMARY.csv',index=False)
    pd.DataFrame(configs).to_csv(OUT/'S55_HISTORICAL_TRAINING.csv',index=False)
    write(OUT/'S55_HISTORICAL_AUDIT.json',dict(status='AUDITED_SEPARATE_REFERENCE',historical_fits=len(configs),
        current_registration_sha256=digest(HERE/'evidence/S55_REGISTRATION.json'),current_training_seeds=[7101,7102,7103],
        historical_training_seeds=[2023,2024,2025],source_packet_split_same=False,
        shared_raw_compact_archive_and_w0_first100_rule=True,training_recipes_and_budgets_same=False,
        input_note='Same raw 256-point, normalized float32 w0 inputs; model-specific native representations differ.',
        precision_note='Historical A100/Torch2.5 environment; current RTX4060/Torch environment. Historical flags not established as identical.',
        no_new_IQ_access=True,no_new_model_prediction=True,no_target_result_used_to_select_historical_arm=True,
        historical_arm_rule='Reuse original source-frozen choices; FAN_source_selected, IB-RFF, WaveMLP and all ASKNet defaults.',
        package_identity_scope='Archive SHA and extraction rule agree; confusion supports and RX/date roles verified. Not a fresh saved-packet-ID audit.',
        checks=checks,evidence_sha256=files))
    lines=['# S55 历史 WiSig 外部基线核查','',
        '已核查四种方法、两子集、四折、三种子的96组历史训练记录。原始压缩子集SHA、w0前100包、TX顺序、日期、RX划分、源训练/验证样本预算均与S55一致；逐RX混淆矩阵的逐TX样本数与当前冻结清单完全一致。历史指标从原始混淆矩阵重算，并与原统计表逐RX复核。没有读取新IQ或运行任何当前目标预测。','',
        '**用于独立历史参考表，不混入S55内部等预算受控排名。** 历史种子2023–2025与当前7101–7103不同，70/30源包划分因此不同；各方法保留原生输入表示、优化器、早停和预算。IB-RFF计入FAN初始化阶段。当前三种Tokenizer统一40轮ERM+EMA、fit-only BN校准；不能把两者描述成相同训练策略或逐种子配对。','',
        'FAN固定使用历史源域决策登记的FAN_source_selected；IB-RFF与WaveMLP同样复用原源域登记选择，ASKNet保留全部官方默认配方复现。未根据本轮目标结果选择旧行。这里只比较相同任务下完整方法的历史表现，不据此宣称普遍SOTA。','',
        '| 数据集 | 方法 | CR RX等权准确率 % | CRD RX等权准确率 % |',
        '| --- | --- | ---: | ---: |']
    sdf=pd.DataFrame(summary)
    for d in ('ManyRx','ManySig'):
        for m in ('IB-RFF','FAN','WaveMLP','ASKNet'):
            f=sdf[(sdf.dataset==d)&(sdf.method==m)].set_index('task')
            lines.append(f'| {d} | {m} | {f.loc["CR","rx_equal_accuracy_pct"]:.3f} | {f.loc["CRD","rx_equal_accuracy_pct"]:.3f} |')
    lines+=['','上述历史同任务比较可作为外部竞争力背景；内部结构贡献由S55三模型的同种子、同包顺序、共同后端和计算控制支持。历史权重未重新推断，历史TF32开关没有被核定为当前相同；不能将新旧差值解释为单一结构的因果作用。','',
        '机器可读审计、逐RX指标和训练更新预算随本目录交付；保留全部历史记录。S53仍按作者决定排除ASKNet，本次只核查已有WiSig结果。']
    (OUT/'S55_HISTORICAL_AUDIT.zh-CN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='AUDITED_SEPARATE_REFERENCE',fits=len(configs),task_cohorts=len(checks),rx_rows=len(rows)),indent=2))

if __name__=='__main__':main()
