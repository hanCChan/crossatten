"""Report the authorized S46-C experiment only after its six-fit seal exists."""
import math
import time
import numpy as np
import torch
from common import CACHE, HERE, HISTORICAL, JOBS, PROTOCOL, csv_write, read, reference, sha, write
from s46c import REG, RUNS, archived_build, authorized, build_fr, predict, selected_cache, setup, stable_seed


def verify_seal():
    protocol = authorized()
    seal = read(HERE/'S46C_SEAL.json')
    expected = {f'f{fold}_s{seed}' for fold,seed in JOBS}
    if (seal['protocol_sha256'] != sha(REG) or set(seal['models']) != expected or
            seal['status'] != 'ALL_SIX_COMPLETE' or seal['optimizer_steps'] != 150000):
        raise PermissionError('All six complete source histories and model hashes are required before report-only access')
    for name, files in seal['models'].items():
        if set(files) != {'metrics.json','run_config.json','history.csv','model.pt'}:
            raise ValueError('Incomplete model seal')
        for file,digest in files.items():
            if sha(RUNS/name/file) != digest:
                raise ValueError(f'Post-seal modification: {name}/{file}')
    return protocol, seal


def model_for(arm,fold,seed,seal):
    dseed = stable_seed('P-H5x160',fold,seed)
    if arm == 'FR':
        name = f'f{fold}_s{seed}'
        model, path, digest = build_fr(dseed), RUNS/name/'model.pt', seal['models'][name]['model.pt']
    else:
        path,digest = reference(arm,fold,seed)
        model = archived_build(arm,dseed)
    if sha(path) != digest:
        raise ValueError(f'Checkpoint digest mismatch: {arm}/{fold}/{seed}')
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    return model.cuda().eval()


def evaluate(seal):
    baseline = read(HISTORICAL/'EVALUATION.json')['records']
    rows = [r for r in baseline if r['arm'] in ('H0','LP')]
    index = {(r['arm'],r['fold'],r['seed'],r['rx']):r for r in rows}
    for fold in (0,1):
        for rx in PROTOCOL['folds'][fold]['dev_val']:
            if rx in PROTOCOL['confirm_receivers'] + PROTOCOL['blind_receivers_never_open'] or rx in PROTOCOL['folds'][fold]['source']:
                raise PermissionError('Invalid report-only receiver')
            cell = selected_cache(CACHE/rx,rx)
            x = torch.tensor(np.asarray(cell['x']),device='cuda')
            y = np.asarray(cell['y'])
            for _,seed in (job for job in JOBS if job[0]==fold):
                for arm in ('H0','LP','FR'):
                    setup(stable_seed('P-H5x160',fold,seed))
                    model = model_for(arm,fold,seed,seal)
                    labels = predict(model,x,128).argmax(1).cpu().numpy()
                    cm = np.bincount(10*y+labels,minlength=100).reshape(10,10)
                    acc = float(cm.trace()/cm.sum())
                    f1 = float((2*cm.diagonal()/np.maximum(cm.sum(0)+cm.sum(1),1)).mean())
                    if arm in ('H0','LP'):
                        historical = index[arm,fold,seed,rx]
                        if not np.array_equal(cm,np.asarray(historical['confusion'])):
                            raise ValueError(f'Existing control parity failed: {arm}/{fold}/{seed}/{rx}')
                    else:
                        rows.append(dict(arm=arm,fold=fold,seed=seed,rx=rx,acc=acc,macro_f1=f1,confusion=cm.tolist()))
                    del model
            del x
            print(f'S46-C report-only RX {fold}/{rx} completed',flush=True)
    return rows


def comparisons(rows,protocol):
    keyed = {(r['arm'],r['fold'],r['seed'],r['rx']):r for r in rows}
    effects, fits, summaries = [], [], []
    for arm in ('H0','LP','FR'):
        values = [r for r in rows if r['arm']==arm]
        for fold,seed in JOBS:
            fit = [r for r in values if (r['fold'],r['seed'])==(fold,seed)]
            fits.append(dict(arm=arm,fold=fold,seed=seed,accuracy_pct=100*float(np.mean([r['acc'] for r in fit])),
                macro_f1_pct=100*float(np.mean([r['macro_f1'] for r in fit])),worst_rx_pct=100*min(r['acc'] for r in fit)))
        rx_means = {rx:100*float(np.mean([r['acc'] for r in values if r['rx']==rx])) for rx in sorted({r['rx'] for r in values})}
        summaries.append(dict(arm=arm,accuracy_pct=100*float(np.mean([r['acc'] for r in values])),
            macro_f1_pct=100*float(np.mean([r['macro_f1'] for r in values])),worst_rx=min(rx_means,key=rx_means.get),
            worst_rx_accuracy_pct=min(rx_means.values()),per_rx_accuracy_pct=rx_means))
    for a,b in (('H0','FR'),('H0','LP'),('FR','LP')):
        deltas = {}
        for fold,seed in JOBS:
            for rx in PROTOCOL['folds'][fold]['dev_val']:
                deltas[fold,seed,rx] = 100*(keyed[a,fold,seed,rx]['acc']-keyed[b,fold,seed,rx]['acc'])
        names = sorted({rx for _,_,rx in deltas})
        per_rx = {rx:float(np.mean([v for k,v in deltas.items() if k[2]==rx])) for rx in names}
        by_rx = np.array(list(per_rx.values()))
        rng = np.random.default_rng(protocol['bootstrap']['seed'])
        ci = np.quantile(by_rx[rng.integers(0,10,(protocol['bootstrap']['replicates'],10))].mean(1),[.025,.975])
        by_fit = [float(np.mean([v for k,v in deltas.items() if k[:2]==job])) for job in JOBS]
        by_fold = [float(np.mean([v for k,v in deltas.items() if k[0]==fold])) for fold in (0,1)]
        rule = by_rx.mean()>=.5 and min(by_fold)>0 and sum(v>0 for v in by_fit)>=5 and ci[0]>0
        effects.append(dict(a=a,b=b,mean_delta_pp=float(by_rx.mean()),conditional_rx_ci95_pp=ci.tolist(),
            fold_deltas_pp=by_fold,fit_deltas_pp=by_fit,per_rx_delta_pp=per_rx,positive_pairs=sum(v>0 for v in by_fit),
            primary_decision_met=bool(rule) if (a,b)==('H0','FR') else None))
    return summaries,fits,effects


@torch.inference_mode()
def benchmark(seal):
    setup(26026)
    timing = []
    for arm in ('H0','LP','FR'):
        model = model_for(arm,0,201,seal)
        for batch in (1,128):
            x = torch.randn(batch,2,8192,device='cuda',generator=torch.Generator(device='cuda').manual_seed(26026))
            for _ in range(10):
                model(x)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            samples = []
            for _ in range(30):
                torch.cuda.synchronize()
                start = time.perf_counter()
                model(x)
                torch.cuda.synchronize()
                samples.append(1000*(time.perf_counter()-start))
            timing.append(dict(arm=arm,batch=batch,median_ms=float(np.median(samples)),p95_ms=float(np.quantile(samples,.95)),
                packets_per_second=1000*batch/float(np.median(samples)),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                model_input_baseline_bytes=base,raw_ms=samples))
        del model
        torch.cuda.empty_cache()
    return timing


def main():
    protocol,seal = verify_seal()
    rows = evaluate(seal)
    summaries,fits,effects = comparisons(rows,protocol)
    csv_write(HERE/'S46C_PER_FIT.csv',fits)
    timing = benchmark(seal)
    write(HERE/'S46C_RESULTS.json',dict(status='COMPLETE',source_seal_sha256=sha(HERE/'S46C_SEAL.json'),
        fits=6,optimizer_steps=seal['optimizer_steps'],summaries=summaries,comparisons=effects,receiver_records=rows,
        tokenizer_conv_macs=dict(H0=42467328,LP=2916352,FR=42467328),
        costs=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,
                   scope='GPU-resident synthetic IQ through RMS/TrueIB to logits. CUDA-synchronized wall time. FP32, TF32 matmul off and cuDNN on.',
                   measurements=timing)))


if __name__=='__main__':
    main()
