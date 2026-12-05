"""All-sealed target evaluation, descriptive paired uncertainty and source-only cost."""
import csv,json,math,time,shutil,hashlib,subprocess,zipfile,os,sys
from pathlib import Path
from collections import defaultdict
from statistics import mean,stdev
import s59 as s
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix


def evaluate():
    plan=s.verified_seal();s.OUT.mkdir(parents=True,exist_ok=True)
    marker=s.OUT/'S59_EVALUATION_SEAL.json'
    if marker.exists():
        record=s.read(marker)
        assert record['all_fits_seal_sha256']==s.digest(s.SEAL)
        for file,h in record['files_sha256'].items():assert s.digest(s.OUT/file)==h
        return
    records=[];txrows=[];decisions=[];cmrows=[]
    ledger={(r['file'],int(r['hdf_row'])):r for r in s.audit_rows()}
    for direction in s.DIRECTIONS:
        data=s.target(direction)
        for job in [j for j in plan['jobs'] if j['direction']==direction]:
            fit=s.verify_fit(job);model=s.build(job['arm'],job['seed']).cuda()
            model.load_state_dict(s.torch.load(s.RUNS/job['id']/'model.pt',map_location='cpu',weights_only=True))
            scores=s.predict(model,data['x']).cpu().numpy();pred=scores.argmax(1);y=data['y']
            path=s.OUT/(job['id']+'.npz')
            s.np.savez_compressed(path,logits=scores,y=y,prediction=pred,hdf_rows=data['rows'],raw_labels=data['raw_labels'])
            records.append(dict(direction=direction,arm=job['arm'],seed=job['seed_label'],
                accuracy_pct=100*accuracy_score(y,pred),macro_f1_pct=100*f1_score(y,pred,average='macro',zero_division=0),
                packets=3000,selected_epoch=fit['selected_epoch'],source_validation_CE=fit['source_validation_CE']))
            cm=confusion_matrix(y,pred,labels=s.np.arange(10))
            for k,label in enumerate([1,2,3,4,5,21,22,23,24,25]):
                ids=y==k
                txrows.append(dict(direction=direction,arm=job['arm'],seed=job['seed_label'],raw_tx_label=label,
                    correct=int((pred[ids]==y[ids]).sum()),packets=int(ids.sum()),accuracy_pct=100*float((pred[ids]==y[ids]).mean())))
                for p,plabel in enumerate([1,2,3,4,5,21,22,23,24,25]):
                    cmrows.append(dict(direction=direction,arm=job['arm'],seed=job['seed_label'],true_raw_label=label,predicted_raw_label=plabel,count=int(cm[k,p])))
            for row,true,guess in zip(data['rows'],data['raw_labels'],pred,strict=True):
                item=ledger[s.FILES[job['target_rx']],int(row)]
                decisions.append(dict(job=job['id'],direction=direction,arm=job['arm'],seed=job['seed_label'],
                    file=s.FILES[job['target_rx']],hdf_row=int(row),true_raw_label=int(true),predicted_class=int(guess),
                    predicted_raw_label=[1,2,3,4,5,21,22,23,24,25][guess],iq_float32_sha256=item['iq_float32_sha256']))
            print(s.now(),'TARGET',job['id'],records[-1]['accuracy_pct'],flush=True)
            del model,scores;s.torch.cuda.empty_cache()
        del data;s.torch.cuda.empty_cache()
    s.write_csv(s.OUT/'S59_PER_FIT.csv',records);s.write_csv(s.OUT/'S59_PER_TX.csv',txrows)
    s.write_csv(s.OUT/'S59_PREDICTIONS.csv',decisions);s.write_csv(s.OUT/'S59_CONFUSION.csv',cmrows)
    s.write(marker,dict(all_fits_seal_sha256=s.digest(s.SEAL),evaluated_at=s.now(),
        unique_target_packets=6000,prediction_decisions=72000,
        files_sha256={p.name:s.digest(p) for p in sorted(s.OUT.iterdir()) if p.suffix in ('.csv','.npz')}))


def count_macs(model,x):
    result={'conv_linear_macs':0,'attention_matrix_macs':0};handles=[]
    def hook(module,inputs,output):
        if isinstance(module,(s.torch.nn.Conv1d,s.torch.nn.Conv2d)):
            result['conv_linear_macs']+=int(output.numel()*module.in_channels//module.groups*s.np.prod(module.kernel_size))
        elif isinstance(module,s.torch.nn.Linear):result['conv_linear_macs']+=int(output.numel()*module.in_features)
        elif module.__class__.__name__=='PlainMHA':
            batch,t,_=inputs[0].shape;result['attention_matrix_macs']+=int(2*batch*t*t*module.inner)
    for module in model.modules():
        if isinstance(module,(s.torch.nn.Conv1d,s.torch.nn.Conv2d,s.torch.nn.Linear)) or module.__class__.__name__=='PlainMHA':
            handles.append(module.register_forward_hook(hook))
    model.eval()
    with s.torch.inference_mode():model(x[:1])
    for h in handles:h.remove()
    result['counted_total_macs']=sum(result.values())
    result['excluded']='FFT, normalization, activations, pooling, bias addition, memory movement'
    return result


def costs():
    path=s.OUT/'S59_COSTS.csv'
    if path.exists():return
    plan=s.verified_seal();arrays=s.source('N210_to_RTL');x=arrays['validation']['x'][:128].clone()
    del arrays;s.torch.cuda.empty_cache();records=[];accounting={}
    for arm in s.ARMS:
        job=next(j for j in plan['jobs'] if j['arm']==arm)
        model=s.build(arm,job['seed']).cuda().eval()
        model.load_state_dict(s.torch.load(s.RUNS/job['id']/'model.pt',map_location='cpu',weights_only=True))
        accounting[arm]=count_macs(model,x)
        for batch,repeats in [(1,100),(128,40)]:
            inputs=x[:batch].clone();latencies=[]
            with s.torch.inference_mode():
                for _ in range(10):model(inputs)
                s.torch.cuda.synchronize();s.torch.cuda.reset_peak_memory_stats()
                for _ in range(repeats):
                    s.torch.cuda.synchronize();t=time.perf_counter();model(inputs);s.torch.cuda.synchronize()
                    latencies.append(1000*(time.perf_counter()-t))
                peak=s.torch.cuda.max_memory_allocated()/2**20
            records.append(dict(arm=arm,batch=batch,parameters=job['parameters'],repeats=repeats,
                p50_batch_ms=float(s.np.percentile(latencies,50)),p95_batch_ms=float(s.np.percentile(latencies,95)),
                packets_per_second=1000*batch/float(s.np.mean(latencies)),torch_peak_allocated_mib=peak,
                counted_total_macs=accounting[arm]['counted_total_macs']))
            del inputs
        del model;s.torch.cuda.empty_cache()
    del x;s.torch.cuda.empty_cache()
    s.write_csv(path,records)
    s.write(s.OUT/'S59_MAC_ACCOUNTING.json',accounting)
    s.write(s.OUT/'S59_COST_PROTOCOL.json',dict(time=s.now(),gpu=s.torch.cuda.get_device_name(),
        torch=str(s.torch.__version__),source_validation_only=True,warmup_batches=10,batches=[1,128],
        timing='device-resident raw IQ, synchronized wall time, includes model preprocessing, excludes host-to-device copy',
        memory='PyTorch peak allocated, includes model and shared128-source-sample resident input; excludes CUDA reserved cache and desktop apps',
        precision='FP32, cuDNN TF32 off, matmul TF32 off'))


def summarize():
    def rows(name):return list(csv.DictReader((s.OUT/name).open(encoding='utf-8')))
    values=rows('S59_PER_FIT.csv');cost=rows('S59_COSTS.csv');summary=[];paired=[]
    lookup={(r['direction'],r['arm'],int(r['seed'])):r for r in values}
    for direction in (*s.DIRECTIONS,'both_directions_equal'):
        for arm in s.ARMS:
            acc=[];f1=[]
            for seed in s.SEEDS:
                chosen=[lookup[d,arm,seed] for d in s.DIRECTIONS] if direction=='both_directions_equal' else [lookup[direction,arm,seed]]
                acc.append(mean(float(r['accuracy_pct']) for r in chosen));f1.append(mean(float(r['macro_f1_pct']) for r in chosen))
            summary.append(dict(direction=direction,arm=arm,accuracy_mean_pct=mean(acc),accuracy_seed_sd_pp=stdev(acc),
                macro_f1_mean_pct=mean(f1),macro_f1_seed_sd_pp=stdev(f1)))
        for comparator in s.ARMS[1:]:
            delta=[]
            for seed in s.SEEDS:
                ds=list(s.DIRECTIONS) if direction=='both_directions_equal' else [direction]
                delta.append(mean(float(lookup[d,s.ARMS[0],seed]['accuracy_pct'])-float(lookup[d,comparator,seed]['accuracy_pct']) for d in ds))
            rng=s.np.random.default_rng(59059)
            draws=s.np.asarray(delta)[rng.integers(0,3,(10000,3))].mean(1)
            paired.append(dict(direction=direction,comparator=comparator,gain_s201_pp=delta[0],gain_s202_pp=delta[1],gain_s203_pp=delta[2],
                mean_gain_pp=mean(delta),seed_sd_pp=stdev(delta),positive_seed_pairs=int(sum(v>0 for v in delta)),
                descriptive_seed_bootstrap_low_pp=float(s.np.percentile(draws,2.5)),descriptive_seed_bootstrap_high_pp=float(s.np.percentile(draws,97.5))))
    s.write_csv(s.OUT/'S59_SUMMARY.csv',summary);s.write_csv(s.OUT/'S59_PAIRED_GAINS.csv',paired)
    lines=['# S59-B：双向跨接收硬件正式结果','',
        '24次正式训练均完成200轮，合计120,000次更新；全部权重封存后统一计算目标预测。',
        '本轮没有依据目标结果改变模型、预算、类别或方向。S58和论文主稿继续冻结。','',
        '| 方向 | 方法 | Accuracy均值% | 种子SD pp | Macro-F1均值% |','|---|---|---:|---:|---:|']
    for r in summary:lines.append(f"| {r['direction']} | {r['arm']} | {r['accuracy_mean_pct']:.3f} | {r['accuracy_seed_sd_pp']:.3f} | {r['macro_f1_mean_pct']:.3f} |")
    lines+=['','## 配对结构差值','',
        '| 方向 | HStem相对 | seed201 pp | seed202 pp | seed203 pp | 平均pp | 描述性种子bootstrap区间pp |',
        '|---|---|---:|---:|---:|---:|---|']
    for r in paired:lines.append(f"| {r['direction']} | {r['comparator']} | {r['gain_s201_pp']:+.3f} | {r['gain_s202_pp']:+.3f} | {r['gain_s203_pp']:+.3f} | {r['mean_gain_pp']:+.3f} | [{r['descriptive_seed_bootstrap_low_pp']:+.3f}, {r['descriptive_seed_bootstrap_high_pp']:+.3f}] |")
    lines+=['','区间按3个配对种子标签重采样，条件于两台固定RX。三种子很少，区间仅描述拟合波动，不是RX总体显著性。不能把72,000次预测决策看成72,000个独立接收机或独立样本；目标只有6,000个唯一包。','',
        '## 推理成本','',
        '| 方法 | Batch | 参数量 | p50批延迟ms | p95批延迟ms | 包/秒 | 峰值分配MiB |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in cost:lines.append(f"| {r['arm']} | {r['batch']} | {int(r['parameters']):,} | {float(r['p50_batch_ms']):.3f} | {float(r['p95_batch_ms']):.3f} | {float(r['packets_per_second']):.1f} | {float(r['torch_peak_allocated_mib']):.1f} |")
    lines+=['','## 源域学习与收敛证据','',
        '| 任务 | 选中轮次 | 源验证CE | 源验证Accuracy% | 最后轮CE | 最后20轮训练CE均值 |',
        '|---|---:|---:|---:|---:|---:|']
    plan=s.verified_seal()
    for job in plan['jobs']:
        h=list(csv.DictReader((s.RUNS/job['id']/'history.csv').open()))
        fit=s.verify_fit(job);best=h[fit['selected_epoch']-1]
        lines.append(f"| {job['id']} | {fit['selected_epoch']} | {fit['source_validation_CE']:.5f} | {float(best['source_accuracy_pct']):.2f} | {float(h[-1]['source_validation_CE']):.5f} | {mean(float(r['training_view_CE']) for r in h[-20:]):.5f} |")
        folder=s.HERE/'fit_logs'/job['id'];folder.mkdir(parents=True,exist_ok=True)
        for name in ('config.json','history.csv','result.json','first_augmented_batch.json'):shutil.copyfile(s.RUNS/job['id']/name,folder/name)
    lines+=['','## 解释范围与交付','',
        '两台RX为N210与RTL，N210只使用A位置。每方向1,600个源训练包、400个源验证包、3,000个目标包，十类TX等权。原文件无事件日志，源验证不独立于源RX／记录，因此不主张严格事件隔离、独立开发RX、接收机硬件因果分离或任意新RX的普遍不变性。',
        'Shen-CE是共同带宽、单源非对抗适配，本轮同样使用A2与AdamW；不可把它当作原论文原生训练方案的完全复现。所有模型的源域欠拟合、不同方向的不利或混合表现都保留，不能把源训练失败全部解释为跨硬件机制差异。',
        'S59-A已进行结构／标签／物理统计审计，本轮不是从未查看任何目标原始数据的盲测。目标模型预测只在全部24组封存后进行，未作目标BN校准或超参选择。',
        '代码、登记、源曲线、逐包预测、逐TX及混淆矩阵推送GitHub；所选权重和完整包保存于本地outputs，权重未自动上传公共仓库。',
        '此前500次源域诊断更新单列，诊断权重已丢弃；不计入24次正式拟合。']
    (s.HERE/'S59_RESULTS.zh-CN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def confusion_figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    values=list(csv.DictReader((s.OUT/'S59_CONFUSION.csv').open()))
    labels=[1,2,3,4,5,21,22,23,24,25];index={v:i for i,v in enumerate(labels)}
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none'}):
        fig,axes=plt.subplots(2,4,figsize=(12,6.8),layout='constrained')
        for i,direction in enumerate(s.DIRECTIONS):
            for j,arm in enumerate(s.ARMS):
                cm=s.np.zeros((10,10),dtype=int)
                for r in values:
                    if r['direction']==direction and r['arm']==arm:
                        cm[index[int(r['true_raw_label'])],index[int(r['predicted_raw_label'])]]+=int(r['count'])
                assert (cm.sum(1)==900).all()
                pct=100*cm/cm.sum(1,keepdims=True);ax=axes[i,j]
                im=ax.imshow(pct,vmin=0,vmax=100,cmap='Blues',interpolation='nearest')
                for y,x in s.np.ndindex((10,10)):
                    if pct[y,x]>=1:ax.text(x,y,f'{pct[y,x]:.0f}',ha='center',va='center',fontsize=6,color='white' if pct[y,x]>55 else '#222222')
                ax.set_xticks(range(10),labels,fontsize=6);ax.set_yticks(range(10),labels,fontsize=6)
                ax.set_title(arm,fontsize=9);ax.set_xlabel('Predicted TX')
                ax.set_ylabel(direction.replace('_to_',' -> ')+'\nTrue TX' if j==0 else 'True TX')
        fig.colorbar(im,ax=axes.ravel().tolist(),label='Row-normalized decisions (%)',shrink=.8)
        fig.suptitle('S59-B: three fixed seeds per direction; 3,000 unique target packets per panel\nCounts aggregate repeated model predictions; two physical RX',fontsize=11)
        for ext in ('png','pdf'):fig.savefig(s.OUT/('S59_CONFUSION_PANELS.'+ext),dpi=250,facecolor='white')
        plt.close(fig)
    s.write(s.OUT/'S59_FIGURE_PROVENANCE.json',dict(source='S59_CONFUSION.csv',
        transform='sum3seeds, normalize each true-TX row by900 decisions; annotate cells >=1% rounded to integer',
        uncertainty='none; descriptive fixed-model counts, not independent packet or RX samples',
        color_range_pct=[0,100],paper_figure_replaced=False))


def publish_and_package():
    s.verified_seal()
    s.write(s.OUT/'S59_COMPLETION.json',dict(status='COMPLETE',completed_at=s.now(),formal_fits=24,formal_updates=120000,
        data_freeze_sha256=s.digest(s.FREEZE),registration_sha256=s.digest(s.REG),all_fits_seal_sha256=s.digest(s.SEAL),
        evidence_files={str(p.relative_to(s.HERE)):s.digest(p) for p in sorted(s.OUT.iterdir()) if p.is_file()}))
    subprocess.run(['git','add','--',str(s.HERE)],cwd=s.ROOT,check=True)
    changed=subprocess.check_output(['git','diff','--cached','--name-only'],cwd=s.ROOT,text=True).splitlines()
    if changed:
        assert all(p.startswith('research/s59_cross_hardware/') for p in changed)
        subprocess.run(['git','-c','user.name=Codex','-c','user.email=codex@users.noreply.github.com','commit','-m',
            'Report all24 sealed S59 cross-hardware fits and source-only costs'],cwd=s.ROOT,check=True)
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=s.ROOT,text=True).strip()
    code="import sys; sys.path.insert(0,'research/hstem_evidence_round3'); from report_completed_round import push_result; push_result('"+head+"')"
    environment=dict(os.environ,HTTPS_PROXY='http://127.0.0.1:78');pushed=False;error=None
    for attempt in range(3):
        try:
            subprocess.run([sys.executable,'-X','utf8','-c',code],cwd=s.ROOT,env=environment,check=True,timeout=120)
            pushed=True;break
        except (subprocess.SubprocessError,OSError) as exc:
            error=type(exc).__name__;time.sleep(10)
    path=Path('D:/crossatten/outputs/S59_CROSS_HARDWARE_RESULTS.zip')
    selected={}
    for p in s.HERE.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':selected['research/'+p.relative_to(s.HERE).as_posix()]=p
    for job in s.read(s.REG)['jobs']:
        for name in ('model.pt','config.json','history.csv','result.json','first_augmented_batch.json'):
            selected['fits/'+job['id']+'/'+name]=s.RUNS/job['id']/name
    selected['execution/ACCESS.jsonl']=s.EXEC/'ACCESS.jsonl'
    for name in ('runner.stdout.log','runner.stderr.log'):
        if (s.EXEC/name).exists():selected['execution/'+name]=s.EXEC/name
    manifest={name:s.digest(p) for name,p in selected.items()}
    delivery=dict(status='COMPLETE_REMOTE_VERIFIED' if pushed else 'COMPLETE_REMOTE_PUSH_PENDING',commit=head,
        remote_verified=pushed,push_error_class=error if not pushed else None,files_sha256=manifest,raw_IQ_included=False,
        checkpoints_included=24,formal_fits=24,formal_updates=120000)
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,p in selected.items():z.write(p,name)
        z.writestr('DELIVERY.json',json.dumps(delivery,indent=2))
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        for name,h in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==h,name
    sha=s.digest(path);path.with_suffix('.zip.sha256').write_text(sha+'  '+path.name+'\n',encoding='ascii')
    s.write(s.EXEC/'DELIVERY.json',dict(**delivery,package=str(path),package_sha256=sha,package_bytes=path.stat().st_size))
    print(s.now(),'S59 COMPLETE',str(path),'commit',head,'remote_verified',pushed,flush=True)


def all_results():
    evaluate();costs();summarize();confusion_figures();publish_and_package()


if __name__=='__main__':all_results()
