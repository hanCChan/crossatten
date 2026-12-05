"""Final tables and a configuration-derived vector schematic; never fill pending scores."""
from c61_common import *
import pandas as pd,numpy as np,re,html


def dataset_name(name):return 'Federated' if name.startswith('Fed_') else name


def summary(frame,method,provenance,eligible=True):
    seeds=frame.groupby('seed').accuracy_pct.mean()
    unit=frame.groupby('unit').accuracy_pct.mean() if 'unit' in frame else None
    return dict(dataset=frame.dataset.iloc[0],task=frame.task.iloc[0],method=method,
        accuracy_pct=float(frame.accuracy_pct.mean()),macro_f1_pct=float(frame.macro_f1_pct.mean()),
        SD_pp=float(seeds.std()),SD_scope='3 fixed seeds after fold/scenario averaging',worst_unit_accuracy_pct=float(unit.min()) if unit is not None else '',
        source_cohort_eligible=bool(eligible),provenance=provenance)


def final_tables():
    assert read(FINAL)['status']=='FROZEN'
    marker=OUT/'FINAL_CORE/EVALUATION_SEAL.json'
    assert read(marker)['status']=='COMPLETE'
    for file,h in read(marker)['files_sha256'].items():assert digest(marker.parent/file)==h
    frame=pd.read_csv(OUT/'FINAL_CORE/RX_METRICS.csv');rows=[]
    # Recompute exported metrics from the independent confusion sufficient statistics.
    for r in frame.itertuples():
        cm=np.asarray(json.loads(r.confusion_json),dtype=np.int64)
        assert cm.sum()==r.packets and abs(100*cm.trace()/cm.sum()-r.accuracy_pct)<1e-8
        den=cm.sum(0)+cm.sum(1);f1=np.divide(2*cm.diagonal(),den,out=np.zeros(len(den)),where=den>0).mean()
        assert abs(100*f1-r.macro_f1_pct)<1e-8
    frame['unit']=frame.dataset+':'+frame.task+':'+frame.rx.astype(str)
    frame['dataset']=frame.dataset.map(dataset_name)
    frame.loc[frame.dataset=='TIFS22','task']='Channel'
    frame.loc[frame.dataset=='TMC','task']='CR'
    for (dataset,task,arm),g in frame.groupby(['dataset','task','arm']):rows.append(summary(g,arm,'frozen final model; aligned source splits'))
    core=rows.copy();cohorts=pd.read_csv(PUB/'BASELINE_REUSE_COHORTS.csv')
    def eligible(dataset,method):
        found=cohorts[(cohorts.dataset==dataset)&(cohorts.method==method)]
        return len(found)==1 and bool(found.iloc[0].cohort_source_eligible)
    # Existing TMC methods are retained; parse only frozen machine-generated table cells.
    table=(ROOT/'publication/tifs_hstem/tables/external.tex').read_text(encoding='utf-8')
    names={'Spec+Siamese':'Ma','Shen-CE':'Shen-CE','Shen-DANN':'Shen-DANN','FAN':'FAN','IB-RFF':'IB-RFF','ASKNet':'ASKNet'}
    number=lambda v:[float(x) for x in re.findall(r'[-+]?\d+(?:\.\d+)?',v)]
    for line in table.splitlines():
        cells=line.split('&');method=cells[0].strip()
        if method not in names:continue
        acc=number(cells[1]);rows.append(dict(dataset='TMC',task='CR',method=names[method],accuracy_pct=acc[0],SD_pp=acc[1],SD_scope='historical 6 fits: 2folds x3seeds',
            macro_f1_pct=number(cells[2])[0],worst_unit_accuracy_pct=number(cells[3])[0],source_cohort_eligible=eligible('TMC',names[method]),
            provenance='historical P-H5x160 native; archived predictions reused, native recipe retained'))
    hist=pd.read_csv(ROOT/'research/s55_wisig_hstem/audit/S55_HISTORICAL_SUMMARY.csv')
    for r in hist.itertuples():rows.append(dict(dataset=r.dataset,task=r.task,method=r.method,accuracy_pct=r.rx_equal_accuracy_pct,
        SD_pp=r.seed_sd_pp,SD_scope='3 fixed historical seeds',macro_f1_pct=r.rx_equal_macro_f1_pct,worst_unit_accuracy_pct=r.worst_seed_averaged_rx_pct,
        source_cohort_eligible=eligible(r.dataset,r.method),provenance='historical native predictions; final core adopts exact2023–2025 source indices; A100 environment disclosed'))
    s53=pd.read_csv(ROOT/'research/s53_shen_tifs2022/results/S53_SUMMARY.csv')
    for method in ('FAN-stage1','IB-RFF-stage2'):
        r=s53[(s53.method==method)&(s53.group=='all')].iloc[0]
        rows.append(dict(dataset='TIFS22',task='Channel',method='FAN' if method.startswith('FAN') else 'IB-RFF',accuracy_pct=r.accuracy_pct_mean,
            SD_pp=r.accuracy_pct_sd,SD_scope='3 fixed seeds after scenario averaging',macro_f1_pct=r.macro_f1_pct_mean,worst_unit_accuracy_pct='',source_cohort_eligible=eligible('TIFS22',method),
            provenance='successful S53 native cohort reused; historical target TF32 mode disclosed'))
    fed=pd.read_csv(ROOT/'research/s60_external/results/SUMMARY.csv')
    for method in ('Shen-CE-common-band','Ma-SingleRX','FAN','IB-RFF'):
        r=fed[(fed.direction=='both_directions_equal')&(fed.arm==method)].iloc[0]
        # S60 adapter's per-fit source quality remains explicitly visible.
        per=pd.read_csv(ROOT/'research/s60_external/results/PER_FIT.csv')
        group=per[per.arm==method]
        ok=True if method=='Shen-CE-common-band' else bool((group.source_accuracy_pct>15).all() and (~group.source_collapse_flag).all())
        rows.append(dict(dataset='Federated',task='CR',method=method,accuracy_pct=r.accuracy_pct,SD_pp=r.seed_sd_pp,SD_scope='3 fixed seeds after direction averaging',
            macro_f1_pct=r.macro_f1_pct,worst_unit_accuracy_pct='',source_cohort_eligible=ok,
            provenance='sealed S59/S60 single-source adaptation; two directions equally weighted'))
    p=OUT/'EXTERNAL/METRICS.csv'
    if p.exists():
        new=pd.read_csv(p);new['dataset']=new.dataset.map(dataset_name)
        new.loc[new.dataset=='TIFS22','task']='Channel'
        for (dataset,task,method),g in new.groupby(['dataset','task','method']):
            rows.append(summary(g,method,'separate source-repaired full cohort; all old failed seeds retained',bool(g.source_learning_verified.all())))
    write_csv(OUT/'FINAL_STRONG_BASELINES.csv',rows);write_csv(OUT/'CROSS_DATASET_CORE_FR.csv',core)
    wifi=read(ROOT/'research/s55_wisig_hstem/evidence/S55_DATA_FREEZE.json')
    write(OUT/'DATASET_CLASS_MAPS.json',dict(TMC=list(range(31,41)),TIFS22=list(range(31,41)),Federated=[1,2,3,4,5,21,22,23,24,25],
        ManyRx=wifi['datasets']['ManyRx']['tx_names'],ManySig=wifi['datasets']['ManySig']['tx_names']))
    # Main-data ablations and all inherited B/C results remain separate protocol blocks.
    ablations=[]
    phases=[('S60-B',ROOT/'research/s60_depth/results/B/RX_METRICS.csv'),('S60-C',ROOT/'research/s60_depth/results/C/RX_METRICS.csv'),('S61-D',OUT/'ABLATION/RX_METRICS.csv')]
    if (OUT/'FINAL_COMPONENTS/RX_METRICS.csv').exists():phases.append(('S61-final-components',OUT/'FINAL_COMPONENTS/RX_METRICS.csv'))
    for phase,path in phases:
        f=pd.read_csv(path);keys=['arm','recipe'] if phase.startswith('S60') else ['variant','mode']
        for key,g in f.groupby(keys):
            rx=g.groupby('rx').accuracy_pct.mean();seed=g.groupby('seed').accuracy_pct.mean()
            ablations.append(dict(phase=phase,variant=str(key),accuracy_pct=float(g.accuracy_pct.mean()),macro_f1_pct=float(g.macro_f1_pct.mean()),
                seed_SD_pp=float(seed.std()),worst_RX_accuracy_pct=float(rx.min()),selection_dataset='TMC historical Dev only'))
    write_csv(OUT/'MAIN_DATASET_ABLATIONS.csv',ablations)
    counts={}
    for dataset in ('TMC','TIFS22','Federated','ManyRx','ManySig'):
        counts[dataset]=len({r['method'] for r in rows if r['dataset']==dataset and r['method'] not in ('HStem','FR') and r['source_cohort_eligible']})
    complete=all(v>=4 for v in counts.values())
    write(OUT/'COMPLETION_CHECK.json',dict(status='COMPLETE_TABLES' if complete else 'INCOMPLETE_BASELINE_QUALIFICATION',
        applicable_source_qualified_external_methods=counts,target_per_entry=5,minimum_per_entry=4,
        all_real_results_preserved=True,protected_RX_confirmation_complete=False,
        independent_data_families=4,evaluation_entries=5,WiSig_subsets_overlap=True))
    lines=['# 最终冻结方案的五条目比较','',f'源学习资格通过的外部方法数：{counts}。',
        'FR为内部对照；历史方法保留原生训练和已审计预测，计算环境差异单独披露。种子SD不是独立RX总体区间。','',
        '| 条目 | 任务 | 方法 | Accuracy% | Macro-F1% | SD pp | 源资格 |','|---|---|---|---:|---:|---:|---|']
    for r in rows:lines.append(f"| {r['dataset']} | {r['task']} | {r['method']} | {r['accuracy_pct']:.3f} | {r['macro_f1_pct']:.3f} | {r['SD_pp']:.3f} | {r['source_cohort_eligible']} |")
    (HERE/'FINAL_RESULTS.zh-CN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    schematic();return complete


def schematic():
    final=read(FINAL);assert final['status']=='FROZEN';c=final['core_config'];parts=[]
    w=1200;h=300+110*c['depth']
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="Frozen final HStem; waveform adapters explicitly shown">')
    parts.append('<rect width="100%" height="100%" fill="white"/><g font-family="Arial, sans-serif" fill="#172b4d" text-anchor="middle">')
    for x,label,layers in [(300,'LoRa: TrueIB + five RF views',final['LoRa_layers']),(900,'WiSig: fixed frequency/phase views',final['WiSig_layers'])]:
        parts.append(f'<text x="{x}" y="35" font-size="24">{label}</text>')
        for i,l in enumerate(layers):
            y=60+100*i;txt=f"Stage {i+1}: {l['in_channels']} → {l['out_channels']}; k={l['kernel']}, s={l['stride']}, g={l['groups']}"
            rule='Conv + BN + GELU' if i<len(layers)-1 else 'Affine Conv'
            parts.extend([f'<rect x="{x-245}" y="{y}" width="490" height="70" rx="8" fill="#e8f0fa" stroke="#376b9c"/>',
                f'<text x="{x}" y="{y+28}" font-size="19">{html.escape(txt)}</text><text x="{x}" y="{y+53}" font-size="17">{rule}</text>'])
            if i<len(layers)-1:parts.append(f'<path d="M{x},{y+72} v25" stroke="#376b9c" stroke-width="2"/>')
        y=80+100*len(layers);parts.append(f'<text x="{x}" y="{y}" font-size="22">{c["token_count"]} × 64 tokens → {c["backend_depth"]} PlainMHA → TX head</text>')
    parts.append(f'<text x="600" y="{h-45}" font-size="18">Frozen hierarchy; LoRa recipe: {html.escape(final["LoRa_training"])}; WiSig recipe: {html.escape(final["WiSig_training"])}</text>')
    parts.append('</g></svg>');OUT.mkdir(parents=True,exist_ok=True);(OUT/'FINAL_MODEL_STRUCTURE.svg').write_text(''.join(parts),encoding='utf-8')
    write(OUT/'SCHEMATIC_PROVENANCE.json',dict(config_sha256=digest(FINAL),svg_sha256=digest(OUT/'FINAL_MODEL_STRUCTURE.svg'),scale='schematic; box size does not encode sequence length'))


def efficiency():
    import engine as e,core_models as cm,cohort_data as data,time,math
    from results_s59 import count_macs
    jobs=read(PUB/'FINAL_CORE_REGISTRATION.json')['jobs'];rows=[]
    for dataset in sorted({j['dataset'] for j in jobs}):
        raw=data.source(dataset,0,next(j['seed_label'] for j in jobs if j['dataset']==dataset))
        x=cm.torch.from_numpy(np.ascontiguousarray(raw['validation']['x'][:128])).cuda();del raw
        for control in (False,True):
            j=next(j for j in jobs if j['dataset']==dataset and j['control']==control)
            cm.setup(j['seed']);m=cm.build(j['config'],j['seed'],dataset,control).cuda().eval()
            m.load_state_dict(cm.torch.load(RUNS/j['id']/'model.pt',map_location='cpu',weights_only=True));mac=count_macs(m,x)
            for batch in (1,128):
                ms=[]
                with cm.torch.inference_mode():
                    for _ in range(10):m(x[:batch])
                    cm.torch.cuda.synchronize();cm.torch.cuda.reset_peak_memory_stats()
                    for _ in range(40):
                        cm.torch.cuda.synchronize();t=time.perf_counter();m(x[:batch]);cm.torch.cuda.synchronize();ms.append(1000*(time.perf_counter()-t))
                rows.append(dict(dataset=dataset,method='FR' if control else 'HStem',batch=batch,parameters=sum(p.numel() for p in m.parameters()),
                    counted_MAC=mac['counted_total_macs'],p50_batch_ms=float(np.percentile(ms,50)),p95_batch_ms=float(np.percentile(ms,95)),
                    throughput_packets_per_second=1000*batch/float(np.mean(ms)),peak_allocated_MiB=cm.torch.cuda.max_memory_allocated()/2**20))
            del m;cm.torch.cuda.empty_cache()
        del x;cm.torch.cuda.empty_cache()
    write_csv(OUT/'FINAL_INFERENCE_EFFICIENCY.csv',rows)
    write(OUT/'EFFICIENCY_PROTOCOL.json',dict(FP32_TF32_off=True,warmup=10,repeats=40,timing='synchronized raw device-resident IQ to logits, includes preprocessing, excludes host transfer',
        MAC='Conv/Linear/PlainMHA counted; excludes FFT, elementwise, normalization, pooling, memory movement',memory='PyTorch peak allocated, not reserved or total GPU'))
    references=[ROOT/'publication/tifs_hstem/tables/native_cost_full.tex',ROOT/'publication/tifs_hstem/tables/native_cost_s42.tex',
        ROOT/'research/s53_shen_tifs2022/analysis/S53_INFERENCE.csv',ROOT/'research/s60_external/results/COSTS.csv',
        ROOT/'06-paper-validation/summary/paper/measured_costs.csv',ROOT/'10-tifs-validation/costs.json']
    import shutil
    refdir=OUT/'HISTORICAL_BASELINE_EFFICIENCY';refdir.mkdir(exist_ok=True)
    for p in references:shutil.copyfile(p,refdir/p.name)
    write(refdir/'PROVENANCE.json',dict(files_sha256={str(p.relative_to(ROOT)):digest(p) for p in references},
        interpretation='Native baseline timing preserved in separate tables; historical A100/RTX and B128/B512 boundaries are not mixed into a same-device ranking.'))


if __name__=='__main__':efficiency();final_tables()
