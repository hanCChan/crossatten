"""Sealed B/C evaluation and reproducible descriptive effects, without protected RX."""
import csv,sys,time,shutil
from statistics import mean
import study as s
import pandas as pd
from sklearn.metrics import f1_score,confusion_matrix
sys.path.insert(0,str(s.ROOT/'research/s59_cross_hardware'))
from results_s59 import count_macs


def factorial_effects(frame):
    p=frame.pivot(index=['fold','seed','rx'],columns=['arm','recipe'],values='accuracy_pct')
    assert not p.isna().any().any(),'Incomplete factorial cells'
    return pd.DataFrame(dict(structure_A2=p['H4','A2']-p['FR','A2'],training_H=p['H4','A2']-p['H4','A'],
        training_FR=p['FR','A2']-p['FR','A'],interaction=(p['H4','A2']-p['H4','A'])-(p['FR','A2']-p['FR','A'])))


def select_depth(rows,cost):
    first=max(r['accuracy_pct'] for r in rows);near=[r for r in rows if r['accuracy_pct']>=first-.2]
    second=max(r['worst_rx_accuracy_pct'] for r in near);near=[r for r in near if r['worst_rx_accuracy_pct']>=second-.2]
    return min(near,key=lambda r:(cost.loc[r['arm'],'p50_batch_ms'],cost.loc[r['arm'],'parameters'],int(r['arm'][1:])))


def entries(study):
    plan=s.verified_seal(study)
    result=[dict(j,path=str(s.RUNS/j['id']/'model.pt'),reused=False) for j in plan['jobs'] if j['study']==study]
    for j in s.read(s.old.REG)['jobs']:
        s.old.verify_fit(j)
        result.append(dict(j,id='reused_'+j['id'],arm='H4',recipe='A2',study=study,
            path=str(s.old.RUNS/j['id']/'model.pt'),reused=True))
    assert len(result)==24
    return result


def evaluate(study):
    out=s.OUT/study;out.mkdir(parents=True,exist_ok=True);seal=out/'EVALUATION_SEAL.json'
    if seal.exists():
        frozen=s.read(seal);assert frozen['fit_seal_sha256']==s.digest(s.sealpath(study))
        for f,h in frozen['files_sha256'].items():assert s.digest(out/f)==h
        return
    rows=[];txrows=[];cms=[]
    for fold in (0,1):
        raw=s.target(study,fold)
        for j in [j for j in entries(study) if j['fold']==fold]:
            s.setup(j['seed']);m=s.build(j['arm'],j['seed']).cuda().eval()
            m.load_state_dict(s.torch.load(j['path'],map_location='cpu',weights_only=True))
            with s.torch.inference_mode():
                logits=s.torch.cat([m(s.torch.from_numpy(s.np.ascontiguousarray(x)).cuda()).cpu()
                    for x in s.np.array_split(raw['x'],math_ceil(len(raw['y'])/128))]).numpy()
            assert s.np.isfinite(logits).all();pred=logits.argmax(1)
            s.np.savez_compressed(out/(j['id']+'.npz'),logits=logits,pred=pred,y=raw['y'],ids=raw['ids'],rx=raw['rx'],raw_row=raw['rows'])
            for rx in s.old.original_data.PROTOCOL['folds'][fold]['dev_val']:
                mask=raw['rx']==s.old.original_data.RX.index(rx);y,p=raw['y'][mask],pred[mask]
                rows.append(dict(arm=j['arm'],recipe=j['recipe'],fold=fold,seed=j['seed_label'],rx=rx,
                    accuracy_pct=100*float((y==p).mean()),macro_f1_pct=100*f1_score(y,p,labels=s.np.arange(10),average='macro',zero_division=0),packets=len(y)))
                cm=confusion_matrix(y,p,labels=s.np.arange(10))
                for k in range(10):
                    txrows.append(dict(arm=j['arm'],recipe=j['recipe'],fold=fold,seed=j['seed_label'],rx=rx,physical_TX=31+k,
                        support=int(cm[k].sum()),correct=int(cm[k,k]),accuracy_pct=100*float(cm[k,k]/cm[k].sum())))
                    for p in range(10):cms.append(dict(arm=j['arm'],recipe=j['recipe'],fold=fold,seed=j['seed_label'],rx=rx,true_TX=31+k,predicted_TX=31+p,count=int(cm[k,p])))
            print(s.now(),'DEV',study,j['id'],100*float((pred==raw['y']).mean()),flush=True)
            del m,logits;s.torch.cuda.empty_cache()
        del raw
    s.write_csv(out/'RX_METRICS.csv',rows);s.write_csv(out/'TX_RX_METRICS.csv',txrows);s.write_csv(out/'CONFUSIONS.csv',cms)
    s.write(seal,dict(status='COMPLETE',fit_seal_sha256=s.digest(s.sealpath(study)),completed_at=s.now(),
        files_sha256={p.name:s.digest(p) for p in out.iterdir() if p.suffix in ('.csv','.npz')}))


def math_ceil(v):
    import math
    return math.ceil(v)


def costs(study):
    out=s.OUT/study;path=out/'COSTS.csv'
    if path.exists():return
    jobs=entries(study);raw=s.old.source_data(0)
    x=s.torch.from_numpy(s.np.ascontiguousarray(raw['validation']['x'][:128])).cuda();del raw
    records=[];account={}
    for arm in sorted({j['arm'] for j in jobs}):
        j=next(j for j in jobs if j['arm']==arm);s.setup(j['seed']);m=s.build(arm,j['seed']).cuda().eval()
        m.load_state_dict(s.torch.load(j['path'],map_location='cpu',weights_only=True));account[arm]=count_macs(m,x)
        for batch in (1,128):
            latency=[]
            with s.torch.inference_mode():
                for _ in range(10):m(x[:batch])
                s.torch.cuda.synchronize();s.torch.cuda.reset_peak_memory_stats()
                for _ in range(40):
                    s.torch.cuda.synchronize();t=time.perf_counter();m(x[:batch]);s.torch.cuda.synchronize()
                    latency.append(1000*(time.perf_counter()-t))
            records.append(dict(arm=arm,batch=batch,parameters=sum(p.numel() for p in m.parameters()),
                p50_batch_ms=float(s.np.percentile(latency,50)),p95_batch_ms=float(s.np.percentile(latency,95)),
                packets_per_second=1000*batch/mean(latency),peak_allocated_mib=s.torch.cuda.max_memory_allocated()/2**20,
                counted_total_MAC=account[arm]['counted_total_macs']))
        del m;s.torch.cuda.empty_cache()
    s.write_csv(path,records);s.write(out/'MAC_ACCOUNTING.json',account)
    s.write(out/'COST_PROTOCOL.json',dict(time=s.now(),gpu=s.torch.cuda.get_device_name(),FP32_both_TF32_off=True,
        timing='synchronized device-resident IQ to logits, preprocessing included, transfer excluded',
        warmup=10,repeats=40,shared_resident_source_inputs=128,memory='PyTorch peak allocated; not reserved or entire device'))


def probes(study):
    out=s.OUT/study;path=out/'SOURCE_LAYER_PROBES.csv'
    if path.exists():return
    jobs=entries(study);records=[]
    for fold in (0,1):
        raw=s.old.source_data(fold)
        # Fixed, class-balanced subset of source train and source validation; no Dev probes.
        chosen={role:s.np.concatenate([s.np.flatnonzero(p['y']==k)[:40] for k in range(10)]) for role,p in raw.items()}
        for j in [j for j in jobs if j['fold']==fold and (study=='B' or j['recipe']=='A2')]:
            s.setup(j['seed']);m=s.build(j['arm'],j['seed']).cuda().eval();capture={};hooks=[]
            def hook(name):
                def collect(module,args,output):capture[name]=output.detach().mean(-1).cpu().numpy()
                return collect
            tokenizer=m.net.embedder.cnn_stem.tokenize
            for name,l in tokenizer.named_modules():
                if isinstance(l,s.torch.nn.GELU):hooks.append(l.register_forward_hook(hook('post_GELU_'+name)))
            hooks.append(tokenizer.register_forward_hook(hook('final_tokenizer')))
            feats={}
            for role in ('train','validation'):
                parts={}
                for ids in s.np.array_split(chosen[role],4):
                    with s.torch.inference_mode():m(s.torch.from_numpy(s.np.ascontiguousarray(raw[role]['x'][ids])).cuda())
                    for name,v in capture.items():parts.setdefault(name,[]).append(v)
                feats[role]={n:s.np.concatenate(v) for n,v in parts.items()}
            ytrain=raw['train']['y'][chosen['train']];yval=raw['validation']['y'][chosen['validation']]
            for name,tr in feats['train'].items():
                # Normalize by training statistics only, then train class means.
                sd=tr.std(0).clip(1e-6);center=tr.mean(0);tr=(tr-center)/sd;va=(feats['validation'][name]-center)/sd
                centroids=s.np.stack([tr[ytrain==k].mean(0) for k in range(10)])
                pred=((va[:,None]-centroids[None])**2).sum(-1).argmin(1)
                records.append(dict(arm=j['arm'],fold=fold,seed=j['seed_label'],layer=name,
                    source_train_probe_packets=400,source_validation_probe_packets=400,
                    source_validation_centroid_accuracy_pct=100*float((pred==yval).mean())))
            for h in hooks:h.remove()
            del m;s.torch.cuda.empty_cache()
        del raw
    s.write_csv(path,records)


def summarize(study):
    out=s.OUT/study;df=pd.read_csv(out/'RX_METRICS.csv');rows=[]
    for (arm,recipe),g in df.groupby(['arm','recipe']):
        rx=g.groupby('rx').accuracy_pct.mean();seeds=g.groupby('seed').accuracy_pct.mean()
        rows.append(dict(arm=arm,recipe=recipe,accuracy_pct=float(g.accuracy_pct.mean()),
            macro_f1_pct=float(g.macro_f1_pct.mean()),seed_sd_pp=float(seeds.std()),worst_rx=rx.idxmin(),worst_rx_accuracy_pct=float(rx.min())))
    s.write_csv(out/'SUMMARY.csv',rows)
    for j in s.read(s.REG)['jobs']:
        if j['study']!=study:continue
        folder=s.HERE/'fit_logs'/j['id'];folder.mkdir(parents=True,exist_ok=True)
        for name in ('config.json','history.csv','result.json'):shutil.copyfile(s.RUNS/j['id']/name,folder/name)
    if study=='B':
        cost=pd.read_csv(out/'COSTS.csv').query('batch==128').set_index('arm')
        selected=select_depth(rows,cost)
        s.write(out/'DEPTH_DECISION.json',dict(status='DEVELOPMENT_SELECTED',selected=selected,protocol_sha256=s.digest(s.HERE/'S60BC_PROTOCOL.zh-CN.md'),
            selection='0.2pp mean accuracy shortlist, 0.2pp worst RX shortlist, B128 p50/parameters/depth',
            independent_confirmation_complete=False,universal_optimality_proven=False))
    else:
        effects=factorial_effects(df)
        effects.to_csv(out/'PAIRED_EFFECTS_BY_RX_SEED.csv');effects.groupby('rx').mean().to_csv(out/'PAIRED_EFFECTS_BY_RX.csv')
        s.write(out/'FACTORIAL_EFFECTS.json',dict(mean_pp=effects.mean().to_dict(),equal_training_compute=False,
            explanation='Whole A vs A2 recipe effect includes two views and joint BN; no component-level physical augmentation attribution.'))
    source=[]
    for j in [j for j in s.read(s.REG)['jobs'] if j['study']==study]:
        fit=s.verify_fit(j);h=pd.read_csv(s.RUNS/j['id']/'history.csv')
        source.append(dict(id=j['id'],selected_epoch=fit['selected_epoch'],source_CE=fit['source_validation_CE'],
            source_accuracy_pct=float(h.loc[h.epoch==fit['selected_epoch'],'source_accuracy_pct'].iloc[0]),
            updates=fit['updates'],original_packet_exposures=fit['original_packet_exposures'],network_input_views=fit['network_input_views'],
            epoch_wall_seconds=float(h.elapsed_seconds.sum())))
    s.write_csv(out/'SOURCE_CONVERGENCE_COST.csv',source)
    lines=[f'# S60-{study} 正式结果','',f'新增18次拟合全部完成200轮、封存后评价。六组四阶段A2权重按登记复用S58。','',
        '| 模型 | 策略 | RX等权Accuracy% | 种子SD pp | Macro-F1% | 最差RX% |','|---|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['arm']} | {r['recipe']} | {r['accuracy_pct']:.3f} | {r['seed_sd_pp']:.3f} | {r['macro_f1_pct']:.3f} | {r['worst_rx_accuracy_pct']:.3f} |")
    lines+=['','Dev为历史研究接收机；同折共享模型、三种子少，不能称独立盲测或普遍最优。Confirm和受保护RX未访问。',
        'B比较深度及计算分配，二阶段含分组投影；C的A/A2更新数与原包曝光相同、网络输入视图不同，不能称等训练计算。',
        '所有逐包logits、逐TX/RX、混淆矩阵、训练曲线、源收敛、推理成本、算术与梯度感受野、源域逐层最近类中心诊断均保留。S58/S59及主稿冻结。']
    (s.HERE/f'S60{study}_RESULTS.zh-CN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def all_results(study):
    evaluate(study);verify(study);costs(study);probes(study);summarize(study)


def verify(study):
    """Recompute the emitted table from saved predictions, independently of evaluation loops."""
    out=s.OUT/study;frame=pd.read_csv(out/'RX_METRICS.csv');decisions=0
    cmframe=pd.read_csv(out/'CONFUSIONS.csv')
    for j in entries(study):
        with s.np.load(out/(j['id']+'.npz'),allow_pickle=False) as p:
            assert s.np.array_equal(p['pred'],p['logits'].argmax(1))
            for rx in s.old.original_data.PROTOCOL['folds'][j['fold']]['dev_val']:
                mask=p['rx']==s.old.original_data.RX.index(rx);y,pred=p['y'][mask],p['pred'][mask]
                expected=frame[(frame.arm==j['arm'])&(frame.recipe==j['recipe'])&(frame.fold==j['fold'])&(frame.seed==j['seed_label'])&(frame.rx==rx)]
                assert len(expected)==1 and len(y)==2000
                assert abs(float(expected.iloc[0].accuracy_pct)-100*float((y==pred).mean()))<1e-8
                assert abs(float(expected.iloc[0].macro_f1_pct)-100*f1_score(y,pred,average='macro',zero_division=0))<1e-8
                cm=cmframe[(cmframe.arm==j['arm'])&(cmframe.recipe==j['recipe'])&(cmframe.fold==j['fold'])&(cmframe.seed==j['seed_label'])&(cmframe.rx==rx)].pivot(index='true_TX',columns='predicted_TX',values='count').to_numpy()
                assert s.np.array_equal(cm,confusion_matrix(y,pred,labels=s.np.arange(10)))
                decisions+=len(y)
    assert len(frame)==120 and decisions==240000
    s.write(out/'VERIFICATION.json',dict(status='PASS',prediction_files=24,packet_decisions=decisions,
        metrics_and_confusions_recomputed=True,all_study_fits_sealed=True))
