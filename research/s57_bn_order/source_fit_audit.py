"""Additive source-only fit check after S57; no new Dev evaluation or updates."""
from s57 import *

def main():
    plan=verified_calibration();registration=PUB/'S57_SOURCE_FIT_AUDIT.json'
    assert not registration.exists(),'Keep this one source-only audit'
    write(registration,dict(status='REGISTERED_SOURCE_ONLY_POST_DIAGNOSTIC',registered_at=now(),
        code_sha256=digest(Path(__file__)),source_roles='same 8000 original fit packets per model; no Dev access',
        models=['Student_end40','B_shuffle'],jobs=[j['id'] for j in plan['jobs']],optimizer_updates=0,
        reason='Source-validation accuracy alone cannot distinguish poor source fitting from source-validation generalization.',
        current_Dev_seal_sha256=digest(OUT/'S57_EVALUATION_SEAL.json'),no_Dev_prediction_or_model_selection=True))
    destination=EXEC/'source_fit_predictions';destination.mkdir(exist_ok=True)
    rows=[];txrows=[];key=None;raw=None;x=None
    for job in plan['jobs']:
        if key!=job['fold']:
            del raw,x;torch.cuda.empty_cache();raw=source_data(job['fold'])['train']
            x=torch.from_numpy(np.ascontiguousarray(raw['x'])).cuda();key=job['fold']
        setup(job['data_seed'])
        snapshot=torch.load(job['resume_path'],map_location='cpu',weights_only=True)
        for variant in ('Student_end40','B_shuffle'):
            model=build(job['data_seed']).cuda().eval()
            state=snapshot['model'] if variant=='Student_end40' else torch.load(MODELS/job['id']/'model.pt',map_location='cpu',weights_only=True)
            model.load_state_dict(state);before=cpu_state(model)
            logits=base.predict(model,x).cpu().numpy();pred=logits.argmax(1);values,cm=metrics(raw['y'],pred)
            assert all(torch.equal(v,before[k]) for k,v in cpu_state(model).items())
            ce=float(F.cross_entropy(torch.from_numpy(logits),torch.from_numpy(raw['y'])))
            path=destination/f'{job["id"]}_{variant}.npz'
            np.savez_compressed(path,logits=logits,y=raw['y'],pred=pred,ids=raw['ids'],raw_row=raw['rows'],confusion=cm)
            rows.append(dict(fold=job['fold'],seed=job['seed'],variant=variant,packets=8000,source_fit_CE=ce,**values,
                prediction_path=str(path),prediction_sha256=digest(path)))
            for tx in range(10):txrows.append(dict(fold=job['fold'],seed=job['seed'],variant=variant,physical_tx=tx+31,
                support=int(cm[tx].sum()),correct=int(cm[tx,tx]),recall_pct=100*float(cm[tx,tx]/cm[tx].sum())))
            del model,logits,state;torch.cuda.empty_cache()
        del snapshot
        print('S57 source-fit only',job['id'],flush=True)
    write_csv(OUT/'S57_SOURCE_FIT_METRICS.csv',rows);write_csv(OUT/'S57_SOURCE_FIT_TX.csv',txrows)
    assert digest(OUT/'S57_EVALUATION_SEAL.json')==read(registration)['current_Dev_seal_sha256']
    frame=pd.DataFrame(rows);valid=pd.read_csv(OUT/'S57_SOURCE_METRICS.csv')
    lines=['# S57 补充：源训练拟合与后续2×2草案','',
        '本检查在S57主诊断后登记，属于仅源域的补充分析；没有新增Dev评价、更新权重或选择参数。六组固定epoch40，完整8000源训练包，以eval模式计算干净输入表现，模型所有状态逐张量保持一致。','',
        '| 状态 | 源训练Accuracy % | 源训练CE | 源验证Accuracy % |','| --- | ---: | ---: | ---: |']
    for v,g in frame.groupby('variant'):
        val=valid[valid.variant==v]
        lines.append(f'| {v} | {g.accuracy_pct.mean():.3f} | {g.source_fit_CE.mean():.6f} | {val.accuracy_pct.mean():.3f} |')
    lines+=['','源训练与源验证表现应一起解读。源训练准确率本身不高时，不能把全部Dev退化解释成仅目标RX泛化失败。当前结果仍不能区分训练预算、AWGN、Adam正则化或EMA滞后各自的作用；拟议2×2对照正是为此服务。','',
        '下一阶段草案：统一使用原四阶段HStem、原数据/两折/201–203种子、Adam0.001/wd0.001、batch128、raw源CE Plateau、EMA0.999、固定seed56056混合fit-only BN；仅改变40/200轮及无AWGN/原0–50dB AWGN。四格各六次，共24次，181,440次优化更新。按S56实测约5–6小时GPU预算，仅为估计。','',
        '40轮两格各15,120更新，200轮两格各75,600更新。每格全部源包/原初始化/数据顺序保持配对，AWGN使用独立固定噪声生成器，干净源训练包校准BN，源验证选模；全部24份权重封存后统一评价Dev。不得只保留有利格或追加种子。','',
        '当前草案未执行。40轮C1需要采用统一混合BN源验证选模，不把只在原epoch40校准的S57诊断结果冒充完整C1训练对照。原A、S56、S57及各自负面结果继续保留。']
    (HERE/'S57_SOURCE_FIT_ADDENDUM.zh-CN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    matrix=[dict(id=f'C{i}_{epoch}ep_{"AWGN" if awgn else "clean"}_f{fold}_s{seed}',cell=f'C{i}',epochs=epoch,
        AWGN_snr_db=[0,50] if awgn else None,fold=fold,seed=seed,batch=128,updates_per_epoch=63,maximum_updates=63*epoch)
        for i,epoch,awgn in ((1,40,False),(2,40,True),(3,200,False),(4,200,True)) for fold in (0,1) for seed in (201,202,203)]
    write_csv(PUB/'S57_NEXT_2X2_DRAFT_MATRIX.csv',matrix)
    write(PUB/'S57_NEXT_2X2_DRAFT.json',dict(status='DRAFT_NOT_STARTED',jobs=matrix,new_fits=24,maximum_optimizer_updates=sum(j['maximum_updates'] for j in matrix),
        common_recipe='Original Shen HStem; Adam0.001/wd0.001/b128; raw-source CE Plateau; EMA0.999; fixed seed56056 mixed fit-only BN',
        source_only_selection='earliest minimum mixed-BN EMA source RX-equal CE',Dev_gate='all24 selected weights sealed together',
        note='Not an executed experiment. S57 fixed-epoch diagnostic is not substituted for a fully source-selected C1 cell.'))
    write(OUT/'S57_SOURCE_FIT_VERIFICATION.json',dict(status='VERIFIED',fixed_models=12,prediction_decisions=96000,
        optimizer_updates=0,Dev_seal_unchanged=True,source_fit_records=len(rows)))
    print(frame.groupby('variant')[['accuracy_pct','source_fit_CE']].mean().to_string(),flush=True)

if __name__=='__main__':main()
