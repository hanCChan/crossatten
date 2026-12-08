"""Idle-device FP32 end-to-end inference of the newly evaluated external models."""
from audit_common import *
import time
import numpy as np
import torch
from sklearn.neighbors import KNeighborsClassifier
from data import prepare_source,source_tensors
from train import setup,build,features
from evaluate import predict


def main():
    setup(65068)
    jobs=read(REGISTRATION)['jobs']
    representatives={}
    for job in jobs:
        key=(job['dataset'],job['method'])
        if key not in representatives and (RUNS/job['id']/'result.json').exists():
            representatives[key]=job
    rows=[]
    gpu=torch.cuda.get_device_name()
    for (_,method),job in representatives.items():
        result=read(RUNS/job['id']/'result.json')
        for name,expected in result['sealed_sha256'].items():
            if digest(RUNS/job['id']/name)!=expected:
                raise ValueError('Benchmark weights changed')
        source,_=prepare_source(job)
        raw=np.ascontiguousarray(source['validation']['x'][:128])
        del source
        model=build(job).cuda().eval()
        model.load_state_dict(torch.load(RUNS/job['id']/'model.pt',map_location='cpu',weights_only=True))
        knn=None
        if method=='Shen-TIFS22-Triplet-CIS':
            arrays,_=source_tensors(job)
            knn=KNeighborsClassifier(n_neighbors=15,metric='euclidean',n_jobs=2)
            knn.fit(features(model,arrays['train']['clean']),arrays['train']['y'])
            del arrays
        for batch in (1,128):
            data=raw[:batch]
            for _ in range(5):
                predict(model,job,data,knn)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            timings=[]
            for _ in range(20):
                torch.cuda.synchronize()
                started=time.perf_counter()
                predict(model,job,data,knn)
                torch.cuda.synchronize()
                timings.append(1000*(time.perf_counter()-started))
            rows.append(dict(dataset=job['dataset'],method=method,batch=batch,parameters=sum(parameter.numel() for parameter in model.parameters()),p50_batch_ms=float(np.median(timings)),p95_batch_ms=float(np.percentile(timings,95)),packets_per_second=1000*batch/float(np.mean(timings)),peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,hardware=gpu,precision='FP32; TF32 off',timing_boundary='decoded host IQ to host probabilities; includes host-device copies, native frontend/resampling and source KNN when applicable; excludes data loading and KNN enrollment',checkpoint_sha256=digest(RUNS/job['id']/'model.pt'),warmup=5,repetitions=20))
        del model,raw,knn
        torch.cuda.empty_cache()
    write_csv(RESULTS/'INFERENCE_COSTS.csv',rows)
    write(EVIDENCE/'INFERENCE_MEASUREMENT.json',dict(status='PASS_NEW_NATIVE_METHODS_ONLY',time=now(),hardware=gpu,precision='FP32, TF32 off',scope='newly completed native external checkpoints; historical external and HStem timings remain separate',comparative_ranking_claim=False,metric_file_sha256=digest(RESULTS/'INFERENCE_COSTS.csv')))
    print('Measured',len(rows),'native inference cases on',gpu,flush=True)


if __name__=='__main__':
    main()
