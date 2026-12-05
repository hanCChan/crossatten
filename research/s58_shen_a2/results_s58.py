"""S58 sealed Dev evaluation, full paired analysis and verified result delivery."""
from s58 import *
import pandas as pd
from hashlib import file_digest
from zipfile import ZipFile,ZIP_DEFLATED

def metrics(y,pred):
    cm=np.bincount(10*y+pred,minlength=100).reshape(10,10);den=cm.sum(0)+cm.sum(1)
    return dict(accuracy_pct=100*float(cm.trace()/cm.sum()),macro_f1_pct=100*float(np.divide(2*cm.diagonal(),den,out=np.zeros(10),where=den>0).mean())),cm

def evaluate():
    plan=verified_seal();OUT.mkdir(exist_ok=True);folder=EXEC/'predictions';folder.mkdir(exist_ok=True)
    sealpath=OUT/'S58_EVALUATION_SEAL.json';assert not sealpath.exists(),'Preserve completed target results'
    entries=[]
    for job in plan['jobs']:
        setup(job['seed']);model=build(job['seed']).cuda().eval()
        model.load_state_dict(torch.load(RUNS/job['id']/'model.pt',map_location='cpu',weights_only=True))
        raw=target_data(job['fold'])
        # Same maximum-batch128 array_split convention as the frozen S56 A predictions.
        with torch.inference_mode():
            logits=torch.cat([model(torch.from_numpy(np.ascontiguousarray(x)).cuda()).cpu()
                for x in np.array_split(raw['x'],math.ceil(len(raw['y'])/128))]).numpy()
        assert np.isfinite(logits).all()
        path=folder/(job['id']+'_Dev.npz')
        np.savez_compressed(path,logits=logits,pred=logits.argmax(1),y=raw['y'],ids=raw['ids'],rx=raw['rx'],raw_row=raw['rows'])
        entries.append(dict(arm='A2',fold=job['fold'],seed=job['seed_label'],path=str(path),sha256=digest(path)))
        print('S58 Dev',job['id'],round(100*float((logits.argmax(1)==raw['y']).mean()),4),flush=True)
        del model,raw;torch.cuda.empty_cache()
    write(sealpath,dict(status='COMPLETE',registration_sha256=digest(REG),fit_seal_sha256=digest(SEAL),predictions=entries,completed_at=now()))

def analyze():
    plan=verified_seal();seal=read(OUT/'S58_EVALUATION_SEAL.json')
    assert seal['registration_sha256']==digest(REG) and seal['fit_seal_sha256']==digest(SEAL)
    reference=read(baseline.OUT/'S56_EVALUATION_SEAL.json')
    oldpred=[dict(item,arm='A_original') for item in reference['predictions'] if item['arm']=='A_original']
    entries=oldpred+seal['predictions'];assert len(entries)==12
    ledger=pd.read_csv(old.PUB/'S56_PACKET_LEDGER.csv').set_index('packet_id')
    rows=[];txrows=[];pooled={a:np.zeros((10,10),dtype=np.int64) for a in ('A_original','A2')};perfitcm={};decisions=0
    for item in entries:
        assert digest(item['path'])==item['sha256']
        with np.load(item['path'],allow_pickle=False) as f:p={k:f[k] for k in f.files}
        assert np.isfinite(p['logits']).all() and np.array_equal(p['pred'],p['logits'].argmax(1))
        meta=ledger.loc[p['ids']]
        assert np.array_equal(meta.label.to_numpy(),p['y']) and np.array_equal(meta.raw_row.to_numpy(),p['raw_row'])
        assert np.array_equal(meta.rx.map(original_data.RX.index).to_numpy(),p['rx'])
        held=original_data.PROTOCOL['folds'][item['fold']]['dev_val']
        assert np.array_equal(np.sort(p['ids']),ledger[ledger.rx.isin(held)].index.to_numpy())
        _,cm=metrics(p['y'],p['pred']);pooled[item['arm']]+=cm
        perfitcm[f'{item["arm"]}_f{item["fold"]}_s{item["seed"]}']=cm.tolist();decisions+=len(p['y'])
        for rx in held:
            mask=p['rx']==original_data.RX.index(rx);m,cm=metrics(p['y'][mask],p['pred'][mask])
            rows.append(dict(arm=item['arm'],fold=item['fold'],seed=item['seed'],rx=rx,packets=int(mask.sum()),**m))
            for tx in range(10):txrows.append(dict(arm=item['arm'],fold=item['fold'],seed=item['seed'],rx=rx,physical_TX=31+tx,
                support=int(cm[tx].sum()),correct=int(cm[tx,tx]),recall_pct=100*float(cm[tx,tx]/cm[tx].sum())))
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'S58_RX_METRICS.csv',index=False);pd.DataFrame(txrows).to_csv(OUT/'S58_TX_RX_METRICS.csv',index=False)
    fit=frame.groupby(['arm','fold','seed'],as_index=False)[['accuracy_pct','macro_f1_pct']].mean();fit.to_csv(OUT/'S58_FIT_METRICS.csv',index=False)
    summaries=[]
    for arm,g in frame.groupby('arm'):
        rx=g.groupby('rx').accuracy_pct.mean();seed=g.groupby('seed').accuracy_pct.mean()
        summaries.append(dict(arm=arm,accuracy_pct=float(g.accuracy_pct.mean()),macro_f1_pct=float(g.macro_f1_pct.mean()),
            seed_sd_pp=float(seed.std(ddof=1)),worst_rx=rx.idxmin(),worst_rx_accuracy_pct=float(rx.min())))
    write_csv(OUT/'S58_SUMMARY.csv',summaries)
    pivot=frame.pivot(index=['fold','seed','rx'],columns='arm',values='accuracy_pct');delta=pivot.A2-pivot.A_original
    rx=delta.groupby('rx').mean();fits=delta.groupby(['fold','seed']).mean();folds=delta.groupby('fold').mean()
    rng=np.random.default_rng(58058);boot=rx.to_numpy()[rng.integers(0,10,(10000,10))].mean(1)
    write(OUT/'S58_COMPARISON.json',dict(A2_minus_A_pp=float(delta.mean()),conditional_RX_ci95_pp=np.quantile(boot,[.025,.975]).tolist(),
        positive_fits=int((fits>0).sum()),positive_RX=int((rx>0).sum()),per_RX_gain_pp=rx.to_dict(),
        per_fit_gain_pp={f'f{k[0]}_s{k[1]}':v for k,v in fits.items()},per_fold_gain_pp={str(k):v for k,v in folds.items()},
        historical97_335_unchanged=True,same_optimizer_updates=True,same_training_compute=False,
        interpretation='Whole A2 vs original AWGN; two-view joint BN and TF32 training mode differ; no component-level causal attribution'))
    write(OUT/'S58_CONFUSIONS.json',dict(class_order=list(range(31,41)),pooled={k:v.tolist() for k,v in pooled.items()},per_fit=perfitcm))
    write(OUT/'S58_VERIFICATION.json',dict(status='VERIFIED',new_models=6,original_reference_models=6,
        prediction_files=12,packet_decisions=decisions,IDs_labels_RX_rows_and_metrics_verified=True,
        original_A_predictions_preserved=True,all6_training_sealed_before_Dev=True))
    return plan

def report():
    summary=pd.read_csv(OUT/'S58_SUMMARY.csv');fits=pd.read_csv(OUT/'S58_FIT_METRICS.csv');effect=read(OUT/'S58_COMPARISON.json')
    records=[verify_fit(j) for j in read(REG)['jobs']];sources=[]
    for r in records:
        f=pd.read_csv(RUNS/r['job']['id']/'history.csv');row=f[f.epoch==r['selected_epoch']].iloc[0]
        sources.append(dict(fold=r['job']['fold'],seed=r['job']['seed_label'],selected_epoch=r['selected_epoch'],
            source_CE=r['source_validation_RX_equal_CE'],source_accuracy_pct=float(row.source_accuracy_pct)))
    write_csv(OUT/'S58_SOURCE_SELECTION.csv',sources)
    lines=['# S58：原Shen TMC2024 HStem＋A2结果','',
        '**六次200轮正式训练与封存后统一Dev评价完成。** 共150,000次优化更新、960万原包曝光、1920万增强视图曝光。原四阶段HStem＋PlainMHA、133,690参数、8192输入与原两折/种子201–203不变。','',
        '| 方案 | RX等权准确率 % | Macro-F1 % | 种子SD pp | 最差RX | 最差准确率 % |',
        '| --- | ---: | ---: | ---: | --- | ---: |']
    for r in summary.itertuples():lines.append(f'| {r.arm} | {r.accuracy_pct:.3f} | {r.macro_f1_pct:.3f} | {r.seed_sd_pp:.3f} | {r.worst_rx} | {r.worst_rx_accuracy_pct:.3f} |')
    lo,hi=effect['conditional_RX_ci95_pp']
    lines+=['',f'A2−原A平均差{effect["A2_minus_A_pp"]:+.3f}pp，条件RX95%区间[{lo:+.3f},{hi:+.3f}]pp；正向fit {effect["positive_fits"]}/6，正向RX {effect["positive_RX"]}/10。区间先平均每RX固定三种子，再按10台历史RX重采样10,000次；同折模型共享，不是新接收机或训练随机性的无条件保证。','',
        '| 折 | 种子 | 原A % | A2 % | A2−A pp |','| ---: | ---: | ---: | ---: | ---: |']
    pivot=fits.pivot(index=['fold','seed'],columns='arm',values='accuracy_pct')
    for (f,s),r in pivot.iterrows():lines.append(f'| {f} | {s} | {r.A_original:.3f} | {r.A2:.3f} | {r.A2-r.A_original:+.3f} |')
    lines+=['','## 源选模','', '| 折 | 种子 | 所选epoch | 源验证CE | 源验证准确率 % |','| ---: | ---: | ---: | ---: | ---: |']
    for r in sources:lines.append(f'| {r["fold"]} | {r["seed"]} | {r["selected_epoch"]} | {r["source_CE"]:.6f} | {r["source_accuracy_pct"]:.3f} |')
    lines+=['','完整保留所有200轮的增强训练CE、干净源验证CE与准确率、学习率和时间；无EMA、无BN重校准、无早停，仅用干净源RX等权CE选模。','',
        'A2直接复用S53已审计函数：两独立视图均附加±150Hz CFO及±π相位，50%普通AWGN0–50dB或50%原Channel（带自身10–40dB噪声）。64原包生成128增强视图，一次联合前向取平均CE；不是两次单独64视图前向。','',
        '原A列复用S56在当前统一FP32、两项TF32关闭口径的原权重预测，97.333%；历史97.335% GPU及Native/Confirm记录不覆盖。A2训练沿用S53双TF32关闭，原A历史训练cuDNN TF32允许；该差异和双视图BN/计算代价均披露，不能把提升或下降单独归因于某一物理扰动。','',
        'Dev为已反复研究的历史RX，本轮不是新的盲测。Confirm四台及六台受保护RX未读取。六组全部封存后才读取新Dev输入，保留所有正、负和混合结果。不根据本结果追加种子、改变增强或训练轮数。','',
        '当前只检验HStem的训练配方迁移，不据此主张共同A2下优于FR或Long-Patch。此前24格W0预算×AWGN矩阵保持未启动。TIFS主稿和已确认论文插图未修改。']
    (HERE/'S58_RESULTS.zh-CN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')

def package(plan):
    files={}
    for p in HERE.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':files['research/'+p.relative_to(HERE).as_posix()]=p
    for job in plan['jobs']:
        for name in ('model.pt','config.json','history.csv','result.json'):files['runs/'+job['id']+'/'+name]=RUNS/job['id']/name
    for item in read(OUT/'S58_EVALUATION_SEAL.json')['predictions']:files['predictions/'+Path(item['path']).name]=Path(item['path'])
    for item in read(baseline.OUT/'S56_EVALUATION_SEAL.json')['predictions']:
        if item['arm']=='A_original':
            p=Path(item['path']);assert digest(p)==item['sha256'];files['original_A_predictions/'+p.name]=p
    for p,h in plan['code_sha256'].items():
        p=Path(p);assert digest(p)==h;files['frozen_code/'+p.relative_to(ROOT).as_posix()]=p
    for name in ('S56_DATA_FREEZE.json','S56_PACKET_LEDGER.csv'):files['source_evidence/'+name]=old.PUB/name
    for p in EXEC.glob('*.log'):files['logs/'+p.name]=p
    files['logs/ACCESS.jsonl']=EXEC/'ACCESS.jsonl'
    target=Path('D:/crossatten/outputs/S58_RESULTS.zip');assert not target.exists(),'Preserve original result package'
    manifest=dict(status='COMPLETE',new_fits=6,optimizer_updates=150000,raw_IQ_included=False,
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),files=[])
    with ZipFile(target,'w',ZIP_DEFLATED,compresslevel=3) as z:
        for name,p in sorted(files.items()):z.write(p,'S58_RESULTS/'+name);manifest['files'].append(dict(path=name,bytes=p.stat().st_size,sha256=digest(p)))
        z.writestr('S58_RESULTS/PACKAGE_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    with ZipFile(target) as z:
        for item in manifest['files']:
            with z.open('S58_RESULTS/'+item['path']) as f:assert file_digest(f,'sha256').hexdigest()==item['sha256']
    target.with_suffix('.zip.sha256').write_text(digest(target)+'  '+target.name+'\n',encoding='utf-8')
    print('S58 verified result archive',target,target.stat().st_size,flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('evaluate','report'));a=p.parse_args()
    if a.mode=='evaluate':evaluate()
    else:
        plan=analyze();report();package(plan)
