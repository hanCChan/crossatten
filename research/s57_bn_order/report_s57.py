"""Audit paired fixed-weight predictions and export the complete BN-order study."""
from s57 import *
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import file_digest

def collect():
    plan=verified_calibration();current=read(OUT/'S57_EVALUATION_SEAL.json')
    assert current['registration_sha256']==digest(REG) and current['calibration_seal_sha256']==digest(SEAL)
    previous=read(base.OUT/'S56_EVALUATION_SEAL.json')
    entries=[dict(x,variant='A_original' if x['arm']=='A_original' else 'B_ordered') for x in previous['predictions']]
    entries+=current['predictions'];assert len(entries)==18
    ledger=pd.read_csv(old.PUB/'S56_PACKET_LEDGER.csv').set_index('packet_id')
    rxrows=[];txrows=[];confusions={};totals={name:np.zeros((10,10),dtype=np.int64) for name in ('A_original','B_ordered','B_shuffle')};count=0
    for item in entries:
        assert digest(item['path'])==item['sha256']
        with np.load(item['path'],allow_pickle=False) as f:p={k:f[k] for k in f.files}
        assert np.isfinite(p['logits']).all() and np.array_equal(p['pred'],p['logits'].argmax(1))
        meta=ledger.loc[p['ids']]
        assert np.array_equal(meta.label.to_numpy(),p['y']) and np.array_equal(meta.raw_row.to_numpy(),p['raw_row'])
        assert np.array_equal(meta.rx.map(data.RX.index).to_numpy(),p['rx'])
        held=data.PROTOCOL['folds'][item['fold']]['dev_val'];assert set(meta.rx)==set(held)
        assert np.array_equal(np.sort(p['ids']),ledger[ledger.rx.isin(held)].index.to_numpy())
        _,total=metrics(p['y'],p['pred']);totals[item['variant']]+=total;count+=len(p['y'])
        confusions[f'{item["variant"]}_f{item["fold"]}_s{item["seed"]}']=total.tolist()
        for rx in held:
            mask=p['rx']==data.RX.index(rx);values,cm=metrics(p['y'][mask],p['pred'][mask])
            rxrows.append(dict(variant=item['variant'],fold=item['fold'],seed=item['seed'],rx=rx,packets=int(mask.sum()),**values))
            for tx in range(10):txrows.append(dict(variant=item['variant'],fold=item['fold'],seed=item['seed'],rx=rx,
                physical_tx=tx+31,support=int(cm[tx].sum()),correct=int(cm[tx,tx]),recall_pct=100*float(cm[tx,tx]/cm[tx].sum())))
    frame=pd.DataFrame(rxrows);frame.to_csv(OUT/'S57_RX_METRICS.csv',index=False)
    pd.DataFrame(txrows).to_csv(OUT/'S57_TX_RX_METRICS.csv',index=False)
    write(OUT/'S57_CONFUSIONS.json',dict(class_order=list(range(31,41)),pooled={k:v.tolist() for k,v in totals.items()},per_fit=confusions,
        scope='Each variant: 6 fixed models, 10 RX across two complementary folds, 60000 decisions; correlated repeats, not independent events'))
    fits=frame.groupby(['variant','fold','seed'],as_index=False)[['accuracy_pct','macro_f1_pct']].mean();fits.to_csv(OUT/'S57_FIT_METRICS.csv',index=False)
    summaries=[]
    for variant,g in frame.groupby('variant'):
        rx=g.groupby('rx').accuracy_pct.mean();seed=g.groupby('seed').accuracy_pct.mean()
        summaries.append(dict(variant=variant,accuracy_pct=float(g.accuracy_pct.mean()),macro_f1_pct=float(g.macro_f1_pct.mean()),
            seed_sd_pp=float(seed.std(ddof=1)),worst_rx=rx.idxmin(),worst_rx_pct=float(rx.min())))
    write_csv(OUT/'S57_SUMMARY.csv',summaries)
    pivot=frame.pivot(index=['fold','seed','rx'],columns='variant',values='accuracy_pct');effects=[]
    for a,b in (('B_shuffle','B_ordered'),('B_shuffle','A_original')):
        delta=pivot[a]-pivot[b];rx=delta.groupby('rx').mean();fit=delta.groupby(['fold','seed']).mean()
        rng=np.random.default_rng(57057);boot=rx.to_numpy()[rng.integers(0,len(rx),(10000,len(rx)))].mean(1)
        effects.append(dict(a=a,b=b,mean_gain_pp=float(delta.mean()),conditional_RX_ci95_pp=np.quantile(boot,[.025,.975]).tolist(),
            positive_fits=int((fit>0).sum()),positive_receivers=int((rx>0).sum()),
            per_fit_gain_pp={f'f{k[0]}_s{k[1]}':v for k,v in fit.items()},per_rx_gain_pp=rx.to_dict()))
    s=pd.DataFrame(summaries).set_index('variant');gap=s.loc['A_original','accuracy_pct']-s.loc['B_ordered','accuracy_pct']
    recovery=(s.loc['B_shuffle','accuracy_pct']-s.loc['B_ordered','accuracy_pct'])/gap
    write(OUT/'S57_COMPARISONS.json',dict(effects=effects,original_A_minus_B_gap_pp=float(gap),gap_recovery_fraction=float(recovery),
        majority_threshold=.5,majority_recovered=bool(recovery>=.5),new_training_runs=0,optimizer_updates=0))
    # Validate all source predictions against the original source-validation roles.
    source_count=0;freeze=read(data.FREEZE)
    for job in plan['jobs']:
        with np.load(freeze['splits'][str(job['fold'])]['path'],allow_pickle=False) as f:expected_ids=f['validation']
        for path in (MODELS/job['id']).glob('*_source.npz'):
            with np.load(path,allow_pickle=False) as f:p={k:f[k] for k in f.files}
            assert np.array_equal(p['ids'],expected_ids)
            meta=ledger.loc[p['ids']];assert np.array_equal(meta.label.to_numpy(),p['y'])
            assert np.array_equal(meta.raw_row.to_numpy(),p['raw_row']) and np.array_equal(p['logits'].argmax(1),p['pred'])
            source_count+=len(p['y'])
    verified_plan()
    write(OUT/'S57_VERIFICATION.json',dict(status='VERIFIED',new_trained_models=0,fixed_calibrated_variants=6,
        Dev_prediction_files=18,new_Dev_prediction_files=6,Dev_packet_decisions=count,source_prediction_files=24,source_packet_decisions=source_count,
        original_resumes_checkpoints_predictions_preserved=True,all_new_models_sealed_before_Dev=True,
        only_BN_buffers_changed=True,all_ordered_replays_tensor_exact=True))
    return plan

def report():
    summary=pd.read_csv(OUT/'S57_SUMMARY.csv');fits=pd.read_csv(OUT/'S57_FIT_METRICS.csv')
    comp=read(OUT/'S57_COMPARISONS.json');source=pd.read_csv(OUT/'S57_SOURCE_METRICS.csv')
    batch=pd.read_csv(OUT/'S57_BATCH_SUMMARY.csv');bn=pd.read_csv(OUT/'S57_BN_CHANNELS.csv')
    lines=['# S57：BN校准批次组成诊断','',
        '**已完成六组固定参数诊断，新增训练0次、优化器更新0次。** 所有原有权重、resume、预测及S56负结果保持不变。六组均固定原epoch40 EMA参数，先逐张量精确复现原有序校准结果，再执行唯一seed56056源训练集随机排列。所有新权重仅BN缓冲变化，完整封存后统一评价Dev。','',
        '| 方案 | RX等权准确率 % | Macro-F1 % | 种子SD pp | 最差RX | 最差RX准确率 % |',
        '| --- | ---: | ---: | ---: | --- | ---: |']
    for r in summary.itertuples():lines.append(f'| {r.variant} | {r.accuracy_pct:.3f} | {r.macro_f1_pct:.3f} | {r.seed_sd_pp:.3f} | {r.worst_rx} | {r.worst_rx_pct:.3f} |')
    for e in comp['effects']:
        lo,hi=e['conditional_RX_ci95_pp']
        lines+=['',f'{e["a"]}−{e["b"]}：{e["mean_gain_pp"]:+.3f}pp，条件RX95%区间[{lo:+.3f},{hi:+.3f}]pp；正向fit {e["positive_fits"]}/6，正向RX {e["positive_receivers"]}/10。']
    lines+=['',f'恢复比例为(new_B−old_B)/(A−old_B)={100*comp["gap_recovery_fraction"]:.2f}%。预先登记的“解释大部分下降”阈值为50%，本轮{"达到" if comp["majority_recovered"] else "未达到"}。该比例描述固定模型/历史Dev条件下的准确率差值，不是对训练机制的完整因果贡献分解。','',
        '## 六组配对结果','',
        '| 折 | 种子 | A % | 原B有序BN % | 新B混合BN % | 新−原B pp |','| ---: | ---: | ---: | ---: | ---: | ---: |']
    pivot=fits.pivot(index=['fold','seed'],columns='variant',values='accuracy_pct')
    for (f,s),r in pivot.iterrows():lines.append(f'| {f} | {s} | {r.A_original:.3f} | {r.B_ordered:.3f} | {r.B_shuffle:.3f} | {r.B_shuffle-r.B_ordered:+.3f} |')
    lines+=['','## 源验证诊断（不新增Student/未校准EMA的Dev测试）','',
        '| 固定epoch40状态 | 六组平均源验证CE | 六组平均准确率 % |','| --- | ---: | ---: |']
    for v,g in source.groupby('variant'):lines.append(f'| {v} | {g.source_RX_equal_CE.mean():.6f} | {g.accuracy_pct.mean():.3f} |')
    lines+=['','Student与原有序EMA源CE均与S56历史第40轮数值复核。新随机混合BN仅在第40轮计算，训练曲线图以单独终点显示，没有虚构逐epoch新曲线。所有模型仍来自40轮短预算；是否优化充分不能由本轮BN干预单独判定。','',
        '## 校准批次组成','',
        '| 数据/顺序 | 折/种子设置数 | 平均纯RX×TX批比例 | 平均主导组≥75%批比例 | 平均每批RX数 | 平均每批TX数 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for (d,v),g in batch.groupby(['dataset','variant']):lines.append(f'| {d}/{v} | {len(g)} | {100*g.pure_batch_fraction.mean():.2f}% | {100*g.dominant_at_least_75pct_fraction.mean():.2f}% | {g.average_unique_rx.mean():.2f} | {g.average_unique_tx.mean():.2f} |')
    lines+=['','纯单组batch与单组占比≥75%的batch是不同概念。S55数据只通过冻结包ID/类别/RX元数据核查，未重读WiSig IQ。','',
        '## BN逐通道统计','',
        '| BN层 | 混合/有序 running_var 比值中位数 | 最小比值 | 最大比值 |','| --- | ---: | ---: | ---: |']
    for layer,g in bn.groupby('layer'):lines.append(f'| {layer} | {g.variance_ratio.median():.4f} | {g.variance_ratio.min():.4f} | {g.variance_ratio.max():.4f} |')
    lines+=['','比值包含六模型各通道，不将通道当独立训练重复。update_bn在各层train模式累计逐batch统计；不同批次组成也改变前层归一化传向深层的激活分布，不能把全部变化简化成单层总体方差估计。当前安装源码与官方v2.5.0实现均已核对：[PyTorch update_bn](https://github.com/pytorch/pytorch/blob/v2.5.0/torch/optim/swa_utils.py)。','',
        '## 研究判断与后续边界','']
    if comp['majority_recovered']:
        lines+=['固定EMA参数、零更新，只改变源校准批次组成就恢复了大部分原准确率下降，支持BN校准批次组成是S56退化的重要实现因素。仍须保留新B与原A之间的剩余差距，不将剩余部分归因于任何单个优化组件。当前没有必要立刻启动24次预算/AWGN矩阵。']
    else:
        lines+=['固定BN校准批次组成未解释大部分下降。应同时审视40轮/2520更新下的源域学习状态、EMA滞后、优化器和去除AWGN的影响；当前证据不能将任一项认定为唯一原因。本轮不自动追加训练；后续如登记2×2预算/AWGN对照，应保留全部六组配对，并避免根据Dev改参数。']
    lines+=['','无论干预方向如何，原S56是特定有序BN实现下的完整结果，不被覆盖。Dev已多次用于历史研究，本轮是机制诊断，不称独立盲测。Confirm四台与六台受保护RX均未读取，TIFS主稿及已确认的图形风格保持原版本。','',
        '图在figures/，PNG用于审阅，PDF为矢量诊断输出，不声称已满足特定期刊定稿要求；各图的源表、无平滑/无筛选记录及元数据见FIGURE_MANIFEST.json。']
    (HERE/'S57_REPORT.zh-CN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')

def package(plan):
    paths={}
    for p in HERE.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':paths['research/'+p.relative_to(HERE).as_posix()]=p
    for p in MODELS.rglob('*'):
        if p.is_file():paths['calibrated_models/'+p.relative_to(MODELS).as_posix()]=p
    for p in (EXEC/'predictions').glob('*.npz'):paths['new_predictions/'+p.name]=p
    for item in read(base.OUT/'S56_EVALUATION_SEAL.json')['predictions']:
        p=Path(item['path']);assert digest(p)==item['sha256'];paths['original_S56_predictions/'+p.name]=p
    for p,h in plan['code_sha256'].items():
        p=Path(p);assert digest(p)==h;paths['frozen_code/'+p.relative_to(ROOT).as_posix()]=p
    for job in plan['jobs']:
        p=Path(job['resume_path']);assert digest(p)==job['resume_sha256'];paths['original_S56_resumes/'+job['id']+'/resume.pt']=p
        p=Path(job['baseline_path']);assert digest(p)==job['baseline_sha256'];paths['original_S56_weights/'+job['id']+'/model.pt']=p
    for p in EXEC.glob('*.log'):paths['logs/'+p.name]=p
    paths['logs/ACCESS.jsonl']=EXEC/'ACCESS.jsonl'
    target=Path('D:/crossatten/outputs/S57_RESULTS.zip')
    assert not target.exists(),'Preserve completed archive'
    manifest=dict(status='COMPLETE',new_training_runs=0,optimizer_updates=0,calibrated_models=6,
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),raw_IQ_included=False,files=[])
    with ZipFile(target,'w',ZIP_DEFLATED,compresslevel=3) as z:
        for name,p in sorted(paths.items()):z.write(p,'S57_RESULTS/'+name);manifest['files'].append(dict(path=name,bytes=p.stat().st_size,sha256=digest(p)))
        z.writestr('S57_RESULTS/PACKAGE_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    with ZipFile(target) as z:
        for r in manifest['files']:
            with z.open('S57_RESULTS/'+r['path']) as f:assert file_digest(f,'sha256').hexdigest()==r['sha256']
    target.with_suffix('.zip.sha256').write_text(digest(target)+'  '+target.name+'\n',encoding='utf-8')
    print('S57 verified result archive',target,target.stat().st_size,flush=True)

if __name__=='__main__':
    plan=collect();report()
    from figures_s57 import main as figures
    figures()
    write(PUB/'S57_EXECUTION_STATUS.json',dict(status='COMPLETE',completed_at=now(),new_training_runs=0,optimizer_updates=0,
        calibration_models=6,Dev_new_prediction_files=6))
    package(plan)
