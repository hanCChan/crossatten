"""Verify frozen A/B predictions, explain recipe/budget changes and export evidence."""
from evaluate_s56 import *
from zipfile import ZipFile,ZIP_DEFLATED

def main():
    plan=verified_seal();seal=read(OUT/'S56_EVALUATION_SEAL.json')
    assert seal['registration_sha256']==digest(REG) and seal['training_seal_sha256']==digest(SEAL)
    assert len(seal['predictions'])==12
    for name,h in seal['csv_sha256'].items():assert digest(OUT/name)==h
    assert seal['comparison_sha256']==digest(OUT/'S56_COMPARISON.json')
    ledger=pd.read_csv(PUB/'S56_PACKET_LEDGER.csv').set_index('packet_id');count=0
    table=pd.read_csv(OUT/'S56_RX_METRICS.csv').set_index(['arm','fold','seed','rx'])
    for item in seal['predictions']:
        assert digest(item['path'])==item['sha256']
        with np.load(item['path'],allow_pickle=False) as f:p={k:f[k] for k in f.files}
        assert np.array_equal(p['pred'],p['logits'].argmax(1))
        expected=ledger.loc[p['ids']]
        assert np.array_equal(expected.label.to_numpy(),p['y']) and np.array_equal(expected.raw_row.to_numpy(),p['raw_row'])
        assert np.array_equal(expected.rx.map(RX.index).to_numpy(),p['rx'])
        held=PROTOCOL['folds'][item['fold']]['dev_val']
        assert set(expected.rx)==set(held) and np.array_equal(np.sort(p['ids']),ledger[ledger.rx.isin(held)].index.to_numpy())
        for rx in held:
            mask=expected.rx.to_numpy()==rx;m,_=metrics(p['y'][mask],p['pred'][mask])
            row=table.loc[item['arm'],item['fold'],item['seed'],rx]
            assert abs(row.accuracy_pct-m['accuracy_pct'])<1e-8 and abs(row.macro_f1_pct-m['macro_f1_pct'])<1e-8
        count+=len(p['y'])
    write(OUT/'S56_VERIFICATION.json',dict(status='VERIFIED',new_models=6,historical_models=6,prediction_files=12,
        packet_decisions=count,labels_IDs_roles_and_metrics=True,old_checkpoints_and_predictions_untouched=True))
    summary=pd.read_csv(OUT/'S56_SUMMARY.csv');fits=pd.read_csv(OUT/'S56_FIT_METRICS.csv');effect=read(OUT/'S56_COMPARISON.json')
    lines=['# S56 原始Shen HStem的W0训练配方迁移结果','',
        '六次W0训练完成并封存，随后对历史A与新增B统一进行Dev评价。原四阶段HStem、五视图、8192点输入、PlainMHA和分类头不变，参数133,690。原数据、160/40源划分、两折与201/202/203种子保持一致。','',
        '**这是整套训练配方迁移比较，不是等训练预算或单因素消融。** A为AdamW、200轮、batch64、AWGN0–50dB、25000更新/fit；B为Adam、40轮、batch128、无增强、EMA0.999与源fit-only BN校准、2520更新/fit。B共15,120更新。EMA/BN重算额外成本没有等价为优化更新。','',
        '| 组别 | RX等权准确率 % | Macro-F1 % | 种子SD pp | 最差RX | 最差准确率 % |',
        '| --- | ---: | ---: | ---: | --- | ---: |']
    for r in summary.itertuples():lines.append(f'| {r.arm} | {r.accuracy_pct:.3f} | {r.macro_f1_pct:.3f} | {r.seed_sd_pp:.3f} | {r.worst_rx} | {r.worst_rx_accuracy_pct:.3f} |')
    lo,hi=effect['conditional_rx_ci95_pp']
    lines+=['',f'B−A平均差值{effect["B_minus_A_pp"]:+.3f}pp，条件RX95%区间[{lo:+.3f},{hi:+.3f}]pp；正向配对{effect["positive_fits"]}/6，正向RX{effect["positive_rx"]}/10。区间先平均同RX三种子，再按10台历史RX重采样10,000次，条件于当前固定模型，不是新RX或训练随机性的无条件保证。','',
        '| 折 | 种子 | A准确率 % | B准确率 % | B−A pp |','| ---: | ---: | ---: | ---: | ---: |']
    pivot=fits.pivot(index=['fold','seed'],columns='arm',values='accuracy_pct')
    for (fold,seed),r in pivot.iterrows():lines.append(f'| {fold} | {seed} | {r.A_original:.3f} | {r.B_W0:.3f} | {r.B_W0-r.A_original:+.3f} |')
    lines+=['','原97.335% GPU开发评估、97.333% Native与历史Confirm96.508%保持原记录。本轮A列是同一批原权重在当前统一FP32、两项TF32关闭、batch128下的独立复评，不能覆盖或混用旧数值。历史A训练cuDNN允许TF32，B训练关闭；数值训练模式也是配方/执行差异之一。','',
        'B的Adam/Plateau/EMA/fit-only BN来自S55固定W0。调度依据raw源验证RX等权CE，选模依据校准EMA的源验证RX等权CE，最早最小值；没有Dev选模、早停或目标BN校准。历史Dev已反复用于研究，不称新盲测。Confirm四台与六台受保护RX均未读取。','',
        '本轮不能将任何提升或下降单独归因于EMA、BN、AWGN或优化器。未追加C组、种子、结构或训练；无论结果正负均完整交付。当前TIFS主稿没有修改。']
    (HERE/'S56_RESULTS.zh-CN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    paths={}
    for p in HERE.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':paths['research/'+p.relative_to(HERE).as_posix()]=p
    for name,h in plan['code_sha256'].items():
        p=Path(name);assert digest(p)==h;paths['frozen_code/'+p.relative_to(ROOT).as_posix()]=p
    for job in plan['jobs']:
        for n in ('model.pt','config.json','history.csv','result.json'):paths['runs/'+job['id']+'/'+n]=RUNS/job['id']/n
    for ref in read(FREEZE)['references']:
        p=Path(ref['checkpoint']);assert digest(p)==ref['checkpoint_sha256'];base=f'A_original_f{ref["fold"]}_s{ref["seed"]}'
        for n in ('model.pt','config.json','metrics.json','history.csv'):paths['runs/'+base+'/'+n]=p.parent/n
    for p in (EXEC/'predictions').glob('*.npz'):paths['predictions/'+p.name]=p
    for p in EXEC.glob('*.log'):paths['logs/'+p.name]=p
    paths['logs/ACCESS.jsonl']=EXEC/'ACCESS.jsonl'
    target=Path('D:/crossatten/outputs/S56_RESULTS.zip');manifest=dict(new_fits=6,historical_fits=6,prediction_files=12,
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),raw_IQ_included=False,files=[])
    with ZipFile(target,'w',ZIP_DEFLATED,compresslevel=3) as z:
        for name,p in sorted(paths.items()):z.write(p,'S56_RESULTS/'+name);manifest['files'].append(dict(path=name,bytes=p.stat().st_size,sha256=digest(p)))
        z.writestr('S56_RESULTS/PACKAGE_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    with ZipFile(target) as z:
        for item in manifest['files']:
            with z.open('S56_RESULTS/'+item['path']) as f:assert file_digest(f,'sha256').hexdigest()==item['sha256']
    target.with_suffix('.zip.sha256').write_text(digest(target)+'  '+target.name+'\n',encoding='utf-8')
    print('S56 verified result archive',target,target.stat().st_size,flush=True)

if __name__=='__main__':main()
