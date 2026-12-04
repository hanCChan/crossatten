"""Independent, interleaved timing audit; preserve the original inference CSV."""
import sys,time,json
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from train_s55 import verified_seal,build,setup,torch,features,RUNS,METHODS
from s55_common import write,digest,now,write_csv
import numpy as np
import pandas as pd

@torch.inference_mode()
def main():
    plan=verified_seal();out=HERE/'audit'
    destination=out/'S55_TIMING_REVIEW.json'
    if destination.exists():
        raise FileExistsError('Preserve the completed timing audit; no repeated best-run selection')
    combinations=[(d,m,b) for d in ('ManyRx','ManySig') for m in METHODS for b in (1,128)]
    rng=np.random.default_rng(55502)
    orders=[rng.permutation(len(combinations)).tolist() for _ in range(5)]
    registration=dict(registered_at=now(),reason='Near-identical class heads showed large throughput variation in the original sequential timing.',
        checkpoint_rule='fixed fold0, seed7101 selected model for every architecture and dataset',
        precision='FP32; matmul and cuDNN TF32 off',seed=55502,blocks=5,warmup=16,repeats=120,
        metric='All 5 blocks retained; report pooled arithmetic-mean throughput, p50 and p95. No fastest-block selection.',
        boundary='GPU resident raw IQ to logits including FFT/phase features; excludes host transfer',
        original_measurement_sha256=digest(HERE/'results/S55_INFERENCE.csv'),
        order=[[dict(dataset=combinations[i][0],method=combinations[i][1],batch=combinations[i][2]) for i in order] for order in orders])
    write(out/'S55_TIMING_REGISTRATION.json',registration)
    rows=[];memory=[]
    for block,order in enumerate(orders,1):
        for index in order:
            dataset,method,batch=combinations[index]
            setup(55502)
            job=next(j for j in plan['jobs'] if (j['dataset'],j['method'],j['fold'],j['seed'])==(dataset,method,0,7101))
            model=build(dataset,method,7101)
            model.load_state_dict(torch.load(RUNS/job['id']/'model.pt',map_location='cpu',weights_only=True))
            model=model.cuda().eval();x=torch.randn(batch,2,256,device='cuda')
            for _ in range(16):model(features(x))
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            for repeat in range(120):
                t=time.perf_counter_ns();model(features(x));torch.cuda.synchronize()
                rows.append(dict(dataset=dataset,method=method,batch=batch,block=block,repeat=repeat,
                    elapsed_ms=(time.perf_counter_ns()-t)/1e6))
            memory.append(dict(dataset=dataset,method=method,batch=batch,block=block,
                peak_mib=torch.cuda.max_memory_allocated()/2**20))
            del x,model;torch.cuda.empty_cache()
        print('S55 timing block',block,'/5',flush=True)
    frame=pd.DataFrame(rows);mem=pd.DataFrame(memory);summary=[]
    for (d,m,b),f in frame.groupby(['dataset','method','batch']):
        blocks=f.groupby('block').elapsed_ms.mean()
        summary.append(dict(dataset=d,method=m,batch=int(b),p50_ms=float(f.elapsed_ms.median()),
            p95_ms=float(f.elapsed_ms.quantile(.95)),mean_ms=float(f.elapsed_ms.mean()),
            packets_per_second=1000*b/float(f.elapsed_ms.mean()),
            block_mean_min_ms=float(blocks.min()),block_mean_max_ms=float(blocks.max()),
            peak_mib=float(mem[(mem.dataset==d)&(mem.method==m)&(mem.batch==b)].peak_mib.max()),
            blocks=5,timed_repeats=len(f)))
    frame.to_csv(out/'S55_TIMING_RAW.csv',index=False)
    mem.to_csv(out/'S55_TIMING_MEMORY.csv',index=False)
    pd.DataFrame(summary).to_csv(out/'S55_TIMING_SUMMARY.csv',index=False)
    write(destination,dict(status='COMPLETE',finished_at=now(),hardware=torch.cuda.get_device_name(),
        torch=torch.__version__,registration_sha256=digest(out/'S55_TIMING_REGISTRATION.json'),
        original_inference_csv_unchanged=digest(HERE/'results/S55_INFERENCE.csv')==registration['original_measurement_sha256'],
        measured_calls=len(rows),results=summary))

if __name__=='__main__':main()
