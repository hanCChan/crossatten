"""S60-A all18 seal gates unified target evaluation; never rewrites S59."""
import external as s
import sys,csv,time,shutil
from statistics import mean,stdev
from sklearn.metrics import f1_score,confusion_matrix
from results_s59 import count_macs


def evaluate():
    p=s.verified_seal();s.OUT.mkdir(parents=True,exist_ok=True);seal=s.OUT/'EVALUATION_SEAL.json'
    if seal.exists():
        record=s.read(seal);assert record['all18_seal_sha256']==s.digest(s.SEAL)
        for f,h in record['files_sha256'].items():assert s.digest(s.OUT/f)==h
        return
    rows=[];tx=[];cms=[]
    labels=[1,2,3,4,5,21,22,23,24,25]
    for direction in s.DIRS:
        raw=s.target(direction)
        for j in [j for j in p['jobs'] if j['direction']==direction]:
            s.setup(j['seed']);m=s.Model(j['arm'],j['seed']).cuda().eval()
            fit=s.verify_fit(j);m.load_state_dict(s.torch.load(s.RUNS/j['id']/'model.pt',map_location='cpu',weights_only=True))
            logits=s.predict(m,raw['x']).cpu().numpy();assert s.np.isfinite(logits).all();pred=logits.argmax(1);y=raw['y']
            s.np.savez_compressed(s.OUT/(j['id']+'.npz'),logits=logits,prediction=pred,y=y,hdf_rows=raw['rows'],raw_labels=raw['raw_labels'])
            rows.append(dict(direction=direction,arm=j['arm'],seed=j['seed_label'],accuracy_pct=100*float((y==pred).mean()),
                macro_f1_pct=100*f1_score(y,pred,labels=s.np.arange(10),average='macro',zero_division=0),
                packets=len(y),selected_epoch=fit['selected_epoch'],source_validation_CE=fit['source_validation_CE'],
                source_accuracy_pct=fit['selected_source_accuracy_pct'],source_collapse_flag=fit['source_collapse_flag']))
            cm=confusion_matrix(y,pred,labels=s.np.arange(10))
            for k,label in enumerate(labels):
                tx.append(dict(direction=direction,arm=j['arm'],seed=j['seed_label'],raw_TX=label,packets=int(cm[k].sum()),correct=int(cm[k,k]),accuracy_pct=100*float(cm[k,k]/cm[k].sum())))
                for v in range(10):cms.append(dict(direction=direction,arm=j['arm'],seed=j['seed_label'],true_raw_TX=label,predicted_raw_TX=labels[v],count=int(cm[k,v])))
            print(s.now(),'TARGET',j['id'],rows[-1]['accuracy_pct'],flush=True)
            del m,logits;s.torch.cuda.empty_cache()
        del raw;s.torch.cuda.empty_cache()
    s.write_csv(s.OUT/'PER_FIT.csv',rows);s.write_csv(s.OUT/'PER_TX.csv',tx);s.write_csv(s.OUT/'CONFUSIONS.csv',cms)
    s.write(seal,dict(status='COMPLETE',all18_seal_sha256=s.digest(s.SEAL),evaluated_at=s.now(),unique_target_packets=6000,
        prediction_decisions=54000,files_sha256={p.name:s.digest(p) for p in s.OUT.iterdir() if p.suffix in ('.csv','.npz')}))


def costs():
    if (s.OUT/'COSTS.csv').exists():return
    plan=s.verified_seal();arrays=s.source('N210_to_RTL');x=arrays['validation']['x'][:128].clone();del arrays
    records=[];accounts={}
    for arm in s.ARMS:
        j=next(j for j in plan['jobs'] if j['arm']==arm);s.setup(j['seed']);m=s.Model(arm,j['seed']).cuda().eval()
        m.load_state_dict(s.torch.load(s.RUNS/j['id']/'model.pt',map_location='cpu',weights_only=True))
        accounts[arm]=count_macs(m,x)
        for batch in (1,128):
            ms=[]
            with s.torch.inference_mode():
                for _ in range(10):m(x[:batch])
                s.torch.cuda.synchronize();s.torch.cuda.reset_peak_memory_stats()
                for _ in range(40):
                    s.torch.cuda.synchronize();t=time.perf_counter();m(x[:batch]);s.torch.cuda.synchronize();ms.append(1000*(time.perf_counter()-t))
            records.append(dict(arm=arm,batch=batch,parameters=j['parameters'],p50_batch_ms=float(s.np.percentile(ms,50)),
                p95_batch_ms=float(s.np.percentile(ms,95)),packets_per_second=1000*batch/mean(ms),
                peak_allocated_mib=s.torch.cuda.max_memory_allocated()/2**20,counted_total_MAC=accounts[arm]['counted_total_macs']))
        del m;s.torch.cuda.empty_cache()
    s.write_csv(s.OUT/'COSTS.csv',records);s.write(s.OUT/'MAC_ACCOUNTING.json',accounts)
    s.write(s.OUT/'COST_PROTOCOL.json',dict(gpu=s.torch.cuda.get_device_name(),FP32_both_TF32_off=True,warmup=10,repeats=40,
        scope='device-resident IQ to logits, preprocessing included; transfer excluded; PyTorch allocated peak; shared128 source packets resident',
        MAC_exclusions='FFT/STFT, normalization, activation, pooling, bias, adaptive-filter elementwise operations; counted Conv/Linear only'))


def summarize():
    plan=s.verified_seal()
    rows=list(csv.DictReader((s.OUT/'PER_FIT.csv').open(encoding='utf-8')))
    parent=list(csv.DictReader((s.parent.OUT/'S59_PER_FIT.csv').open(encoding='utf-8')))
    joined=rows+parent;lookup={(r['direction'],r['arm'],int(r['seed'])):r for r in joined};summary=[];paired=[];training=[]
    for direction in [*s.DIRS,'both_directions_equal']:
        dirs=list(s.DIRS) if direction=='both_directions_equal' else [direction]
        for arm in (*s.parent.ARMS,*s.ARMS):
            acc=[mean(float(lookup[d,arm,seed]['accuracy_pct']) for d in dirs) for seed in s.SEEDS]
            f1=[mean(float(lookup[d,arm,seed]['macro_f1_pct']) for d in dirs) for seed in s.SEEDS]
            summary.append(dict(direction=direction,arm=arm,accuracy_pct=mean(acc),seed_sd_pp=stdev(acc),macro_f1_pct=mean(f1),
                external_method=arm in (*s.ARMS,s.parent.ARMS[-1])))
            if arm!=s.parent.ARMS[0]:
                delta=[mean(float(lookup[d,s.parent.ARMS[0],seed]['accuracy_pct'])-float(lookup[d,arm,seed]['accuracy_pct']) for d in dirs) for seed in s.SEEDS]
                paired.append(dict(direction=direction,comparator=arm,gain_201_pp=delta[0],gain_202_pp=delta[1],gain_203_pp=delta[2],mean_gain_pp=mean(delta)))
    for j in plan['jobs']:
        fit=s.verify_fit(j);hist=list(csv.DictReader((s.RUNS/j['id']/'history.csv').open(encoding='utf-8')))
        updates=fit['updates'];inputs=fit['network_input_views'];seconds=sum(float(r['elapsed_seconds']) for r in hist)
        if j['arm']==s.ARMS[-1]:
            parentjob=next(v for v in plan['jobs'] if v['direction']==j['direction'] and v['seed_label']==j['seed_label'] and v['arm']==s.ARMS[1])
            prev=s.verify_fit(parentjob);updates+=prev['updates'];inputs+=prev['network_input_views']
            seconds+=sum(float(r['elapsed_seconds']) for r in csv.DictReader((s.RUNS/parentjob['id']/'history.csv').open(encoding='utf-8')))
        training.append(dict(id=j['id'],selected_source_accuracy_pct=fit['selected_source_accuracy_pct'],source_collapse_flag=fit['source_collapse_flag'],
            stage_updates=fit['updates'],cumulative_updates_including_FAN=updates,cumulative_input_views=inputs,training_epoch_wall_seconds_including_FAN=seconds))
        folder=s.HERE/'fit_logs'/j['id'];folder.mkdir(parents=True,exist_ok=True)
        for name in ('config.json','history.csv','result.json'):shutil.copyfile(s.RUNS/j['id']/name,folder/name)
    s.write_csv(s.OUT/'SUMMARY.csv',summary);s.write_csv(s.OUT/'PAIRED_GAINS.csv',paired);s.write_csv(s.OUT/'TRAINING_COST.csv',training)
    lines=['# S60-A 正式结果','', '18个新增阶段封存后统一评价；与冻结S59四模型并列，外部方法共四种。','',
        '| 方向 | 方法 | Accuracy% | 种子SD pp | Macro-F1% |','|---|---|---:|---:|---:|']
    for r in summary:lines.append(f"| {r['direction']} | {r['arm']} | {r['accuracy_pct']:.3f} | {r['seed_sd_pp']:.3f} | {r['macro_f1_pct']:.3f} |")
    lines+=['','完整方法比较：Ma为SingleRX适配，FAN/IB为LoRa输入适配，Shen-CE沿用S59共同带宽/A2适配。',
        '所有失败或源坍塌阶段保留，不能将其低分解释为成功复现的原方法上限。IB累计成本包括FAN。',
        '三种子和两台已公开目标RX仅支持条件性描述，不是新RX总体显著性或新盲测。S58/S59和主稿保持冻结。']
    (s.HERE/'S60A_RESULTS.zh-CN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def verify():
    rows=list(csv.DictReader((s.OUT/'PER_FIT.csv').open(encoding='utf-8')));assert len(rows)==18
    lookup={(r['direction'],r['arm'],int(r['seed'])):r for r in rows};decisions=0
    for j in s.verified_seal()['jobs']:
        with s.np.load(s.OUT/(j['id']+'.npz'),allow_pickle=False) as p:
            assert s.np.array_equal(p['prediction'],p['logits'].argmax(1)) and len(p['y'])==3000
            r=lookup[j['direction'],j['arm'],j['seed_label']]
            assert abs(float(r['accuracy_pct'])-100*float((p['y']==p['prediction']).mean()))<1e-8
            assert abs(float(r['macro_f1_pct'])-100*f1_score(p['y'],p['prediction'],average='macro',zero_division=0))<1e-8
            decisions+=len(p['y'])
    assert decisions==54000
    s.write(s.OUT/'VERIFICATION.json',dict(status='PASS',prediction_files=18,packet_decisions=decisions,
        metrics_recomputed=True,all18_sealed=True))


def all_results():evaluate();verify();costs();summarize()
