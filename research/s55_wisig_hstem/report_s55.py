"""Verify all S55 predictions, measure inference and produce a result archive."""
from evaluate_s55 import *
import pandas as pd
from time import perf_counter_ns
from zipfile import ZipFile,ZIP_DEFLATED
import subprocess

def verify_predictions(plan):
    seal=read(OUT/'S55_EVALUATION_SEAL.json')
    assert seal['registration_sha256']==digest(REG) and seal['training_seal_sha256']==digest(SEAL)
    for name,value in seal['csv_sha256'].items():assert digest(OUT/name)==value
    frames={d:pd.read_csv(PUB/f'S55_{d}_PACKETS.csv').set_index('packet_id') for d in ('ManyRx','ManySig')}
    jobs={j['id']:j for j in plan['jobs']}
    rx_metrics=pd.read_csv(OUT/'S55_RX_METRICS.csv').set_index(['dataset','method','fold','seed','task','rx'])
    count=0
    for item in seal['predictions']:
        assert digest(item['path'])==item['sha256'];job=jobs[item['job_id']]
        with np.load(item['path'],allow_pickle=False) as f:p={k:f[k] for k in f.files}
        assert np.array_equal(p['pred'],p['logits'].argmax(1)) and np.isfinite(p['logits']).all()
        ledger=frames[job['dataset']].loc[p['ids']]
        assert np.array_equal(ledger.label.to_numpy(),p['y']) and np.array_equal(ledger.rx_index.to_numpy(),p['rx'])
        assert np.array_equal(ledger.day.to_numpy(),p['day'])
        _,held=receivers(job['dataset'],job['fold']);days=(1,2) if item['task']=='CR' else (3,4)
        expected=frames[job['dataset']];expected=expected[expected.rx.isin(held)&expected.day.isin(days)].index.to_numpy()
        assert np.array_equal(np.sort(p['ids']),np.sort(expected))
        for rx in held:
            mask=p['rx']==RX[job['dataset']].index(rx)
            m,_=metrics(p['y'][mask],p['pred'][mask],10 if job['dataset']=='ManyRx' else 6)
            row=rx_metrics.loc[(job['dataset'],job['method'],job['fold'],job['seed'],item['task'],rx)]
            assert abs(m['accuracy_pct']-row.accuracy_pct)<1e-8 and abs(m['macro_f1_pct']-row.macro_f1_pct)<1e-8
        count+=len(p['y'])
    write(OUT/'S55_VERIFICATION.json',dict(status='VERIFIED',models=72,prediction_files=len(seal['predictions']),
        packet_decisions=count,identities_labels_roles_and_metrics_verified=True,original_predictions_preserved=True))

@torch.inference_mode()
def measure(plan):
    records=[]
    for dataset in ('ManyRx','ManySig'):
        for method in METHODS:
            setup(7101);model=build(dataset,method,7101).cuda().eval()
            job=next(j for j in plan['jobs'] if j['dataset']==dataset and j['method']==method and j['seed']==7101 and j['fold']==0)
            model.load_state_dict(torch.load(RUNS/job['id']/'model.pt',map_location='cpu',weights_only=True))
            for batch in (1,128):
                x=torch.randn((batch,2,256),device='cuda')
                for _ in range(12):model(features(x))
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();times=[]
                for _ in range(60):
                    t=perf_counter_ns();model(features(x));torch.cuda.synchronize();times.append((perf_counter_ns()-t)/1e6)
                records.append(dict(dataset=dataset,method=method,batch=batch,parameters=job['parameters'],p50_ms=float(np.median(times)),
                    p95_ms=float(np.percentile(times,95)),packets_per_second=1000*batch/float(np.mean(times)),
                    torch_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,hardware=torch.cuda.get_device_name(),
                    numeric_mode='FP32; both TF32 flags off',boundary='GPU raw IQ to logits incl FFT/phase features; no host transfer',warmup=12,repeats=60))
                del x
            del model;torch.cuda.empty_cache()
    write_csv(OUT/'S55_INFERENCE.csv',records)

def report(plan):
    summary=pd.read_csv(OUT/'S55_SUMMARY.csv');pairs=pd.read_csv(OUT/'S55_PAIRED_RX.csv')
    fits=[verify_fit(j) for j in plan['jobs']]
    lines=['# S55 WiSig 跨波形正式结果','',
        '**72/72阶段训练完成并封存；同一套权重完成CR与CRD统一评价。**','',
        f"共{sum(r['updates'] for r in fits):,}次优化更新，{sum(r['epochs_completed'] for r in fits)}个epoch。未使用目标接收机或D3/D4训练、选模、增强选择和BN校准。所有种子与失败结果保留。",'',
        'W0固定采用历史ERM+EMA0.999、40轮、源训练数据BN重校准、源验证RX等权CE最小选模；没有辅助预训练或在线物理增强。当前数据与接收机多次用于历史研究，属于冻结协议复验，不称全新盲测。ManyRx/ManySig存在共享信号，分开呈现。','',
        '| 数据集 | 方法 | 任务 | RX等权Accuracy | 种子SD pp | RX等权F1 | 包等权Accuracy | 最差RX | 条件RX95%区间 |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |']
    for r in summary.itertuples():
        lines.append(f'| {r.dataset} | {r.method} | {r.task} | {r.rx_equal_accuracy_pct:.3f} | {r.seed_sd_pp:.3f} | {r.rx_equal_macro_f1_pct:.3f} | {r.packet_accuracy_pct:.3f} | {r.worst_seed_averaged_rx_pct:.3f} | [{r.conditional_rx_ci_low_pct:.3f}, {r.conditional_rx_ci_high_pct:.3f}] |')
    lines+=['','| 数据集 | 任务 | HStem相对 | 平均增益pp | 条件RX95%区间pp | 正向RX数 |','| --- | --- | --- | ---: | --- | --- |']
    for r in pairs.itertuples():
        lines.append(f'| {r.dataset} | {r.task} | {r.comparator} | {r.mean_gain_pp:+.3f} | [{r.conditional_rx_ci_low_pp:+.3f}, {r.conditional_rx_ci_high_pp:+.3f}] | {r.positive_receivers}/{r.receivers} |')
    lines+=['','区间先对同RX平均三个固定种子，再以RX成组重采样10,000次，条件于当前模型、历史接收机和协议；不把包、种子或重叠子集当作独立接收机总体。最差RX为同RX先平均种子再取最小。','',
        'ManyRx CRD 89%/91%、ManySig CRD 94%/95%为研发期望，不参与选模或删减结果。方法优势必须结合配对差值、条件区间和最差RX解释。','',
        '外部基线依据历史同协议审计单独呈现。输入、训练配方或源划分未严格匹配的历史行不混入当前三种内部结构的受控排名。ASKNet只保留历史WiSig参考；S53中仍排除。','',
        'HStem/FR使用相同Shared CNN、32×64 token、普通MHA和32频谱bin的名义感受野；Tokenizer MAC同为2,097,152。该感受野位于整包FFT后的频谱坐标，不是32个原始时间采样点。FR为初始化满秩的单次长投影加通道处理，不主张非线性网络容量完全相等。','',
        '推理效率见S55_INFERENCE.csv；测量包括GPU内FFT/相位前端，不包括主机传输。TIFS主稿未修改，未访问六台受保护Shen RX。']
    (HERE/'S55_RESULTS.zh-CN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    (HERE/'tables').mkdir(exist_ok=True)
    tex=[r'\begin{tabular}{lllrr}',r'\hline',r'Dataset & Method & Task & Accuracy (\%) & Macro-F1 (\%) \\',r'\hline']
    for r in summary.itertuples():tex.append(f'{r.dataset} & {r.method} & {r.task} & {r.rx_equal_accuracy_pct:.3f} & {r.rx_equal_macro_f1_pct:.3f}'+r' \\')
    tex.extend([r'\hline',r'\end{tabular}',''])
    (HERE/'tables/s55_results.tex').write_text('\n'.join(tex),encoding='utf-8',newline='\n')

def package(plan):
    files={}
    for p in HERE.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':files['research/'+p.relative_to(HERE).as_posix()]=p
    for job in plan['jobs']:
        for name in ('model.pt','history.csv','config.json','result.json'):files[f"runs/{job['id']}/{name}"]=RUNS/job['id']/name
    for p in (EXEC/'predictions').glob('*.npz'):files['predictions/'+p.name]=p
    for p in EXEC.glob('*.log'):files['logs/'+p.name]=p
    target=Path('D:/crossatten/outputs/S55_RESULTS.zip')
    manifest=dict(training_stages=72,git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        original_compact_pickle_included=False,manuscript_modified=False,files=[])
    with ZipFile(target,'w',ZIP_DEFLATED,compresslevel=3) as z:
        for name,p in sorted(files.items()):
            z.write(p,'S55_RESULTS/'+name);manifest['files'].append(dict(path=name,bytes=p.stat().st_size,sha256=digest(p)))
        z.writestr('S55_RESULTS/PACKAGE_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    with ZipFile(target) as z:
        for r in manifest['files']:
            with z.open('S55_RESULTS/'+r['path']) as f:assert file_digest(f,'sha256').hexdigest()==r['sha256']
    target.with_suffix('.zip.sha256').write_text(digest(target)+'  '+target.name+'\n',encoding='utf-8')
    print('S55 verified result archive',target,target.stat().st_size,flush=True)

if __name__=='__main__':
    plan=verified_seal();verify_predictions(plan);measure(plan);report(plan);package(plan)
