"""Synthetic-input inference cost audit for frozen OSU method architectures."""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'research/s65_external_audit'))
sys.path.insert(0, str(ROOT / 'research/s50_osu_ma'))
import osu_external_baselines as osu
from run_experiment import build as build_s50, logits as logits_s50
from siamese import spectrum
from shen_tifs22_native import cis
from audit_common import write_csv, write, now
import baseline_models


def count_conv_linear_mac(model, forward, device, batch):
    total = {'mac': 0}
    def hook(module, inputs, output):
        value = output[0] if isinstance(output, (tuple, list)) else output
        if isinstance(module, nn.ConvTranspose1d):
            total['mac'] += inputs[0].shape[0] * inputs[0].shape[1] * inputs[0].shape[-1] * (module.out_channels // module.groups) * int(np.prod(module.kernel_size))
        elif isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            total['mac'] += value.numel() * (module.in_channels // module.groups) * int(np.prod(module.kernel_size))
        elif isinstance(module, nn.Linear):
            total['mac'] += value.numel() * module.in_features
    handles = [m.register_forward_hook(hook) for m in model.modules()
               if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose1d, nn.Linear))]
    try:
        with torch.inference_mode():
            forward(torch.randn(batch, 2, 8192, device=device))
    finally:
        for handle in handles: handle.remove()
    return total['mac'] / batch


def build_cases():
    cases = {}
    for method, arm in [('HStem-A2','HStem-MHA'),('A2-FR','CM-LP-FR-MHA'),('A2-Long-Patch','Long-Patch-MHA'),('Ma-Spec-Siamese','Ma-Spec-Siamese')]:
        model = build_s50(arm, 501543992).cuda().eval()
        def forward(x, model=model, arm=arm):
            if arm == 'Ma-Spec-Siamese': return model(spectrum(torch.complex(x[:,0],x[:,1])))[0]
            return logits_s50(model, arm, x)
        cases[method] = (model, forward)
    for method in ('FAN','IB-RFF'):
        model=baseline_models.build('FAN-stage1', 501543992).cuda().eval()
        def forward(x, model=model): return model(baseline_models.normalize(x))[1]
        cases[method]=(model,forward)
    model=osu.FederatedCentral().cuda().eval()
    cases['Federated-Centralized-Contrastive']=(model,lambda x,model=model:model(x))
    triplet=osu.Extractor(501543992).cuda().eval()
    bank=np.load(osu.RUNS/'OSU_Shen_TIFS22_Triplet_CIS_s5101'/'source_knn.npz',allow_pickle=False)
    classifier=KNeighborsClassifier(n_neighbors=15,metric='euclidean',n_jobs=2).fit(bank['features'],bank['labels'])
    def triplet_forward(x,model=triplet,classifier=classifier):
        features=torch.cat([model(cis(block)) for block in x.split(64)])
        pred=classifier.predict(features.cpu().numpy())
        return torch.from_numpy(pred).to(x.device)
    cases['Shen-TIFS22-Triplet-CIS']=(triplet,triplet_forward)
    return cases


def main():
    torch.manual_seed(65092026); torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    device='cuda'; cases=build_cases(); rows=[]; profile=[]
    for method,(model,forward) in cases.items():
        params=sum(p.numel() for p in model.parameters())
        for batch in (1,128):
            x=torch.randn(batch,2,8192,device=device)
            # Warm up lazy CUDA kernels and caches before timing.
            with torch.inference_mode():
                for _ in range(8): forward(x)
            torch.cuda.synchronize()
            if batch==1:
                mac_per_packet=count_conv_linear_mac(model,forward,device,batch)
                profile.append(dict(method=method,parameters=params,neural_MAC_per_packet=int(mac_per_packet),
                                    counted_operations='actual Conv1D/2D/3D, ConvTranspose1D, Linear layers only; FFT/STFT, attention matrix products outside modules, normalization, activation, pooling, kNN excluded'))
            torch.cuda.reset_peak_memory_stats()
            measurements=[]
            with torch.inference_mode():
                for _ in range(40):
                    torch.cuda.synchronize(); start=time.perf_counter_ns()
                    forward(x)
                    torch.cuda.synchronize(); measurements.append((time.perf_counter_ns()-start)/1e6)
            rows.append(dict(method=method,batch=batch,parameters=params,
                             p50_batch_ms=float(np.percentile(measurements,50)),
                             p95_batch_ms=float(np.percentile(measurements,95)),
                             packets_per_second=float(batch/(np.median(measurements)/1000)),
                             peak_allocated_MiB=float(torch.cuda.max_memory_allocated()/1024**2),
                             hardware=torch.cuda.get_device_name(),precision='FP32, TF32 disabled',
                             input='synthetic 2x8192 IQ; device-resident input; preprocessing included when part of the registered method',
                             warmup=8,repetitions=40))
            del x; torch.cuda.empty_cache()
            print(method,batch,'p50',rows[-1]['p50_batch_ms'],'p95',rows[-1]['p95_batch_ms'],flush=True)
        del model,forward; torch.cuda.empty_cache()
    out=osu.RESULTS
    write_csv(out/'OSU_INFERENCE_EFFICIENCY.csv',rows)
    write_csv(out/'OSU_NEURAL_MAC_ACCOUNTING.csv',profile)
    write(out/'OSU_EFFICIENCY_SEAL.json',dict(status='PASS',measured_at=now(),hardware=torch.cuda.get_device_name(),
         batch_sizes=[1,128],warmup=8,repetitions=40,synthetic_IQ_only=True,target_IQ_loaded=False,
         target_predictions_read=False,TF32=False,MAC_scope=profile[0]['counted_operations'],
         preprocessing_scope='Counts/method latency include deterministic tensor frontends (CIS/STFT) but MAC hooks omit FFT/STFT and non-Conv/Linear arithmetic; Triplet timing includes source KNN prediction.',
         timing='device-resident synthetic IQ to predictions; p50/p95 across 40 synchronized calls'))
    print(json.dumps(dict(status='PASS',rows=rows,macs=profile),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
