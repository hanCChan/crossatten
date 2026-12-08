"""Pre-registered source-only short diagnostic; never a qualified baseline fit."""
from audit_common import *
import argparse
import math
import numpy as np
import torch
from torch.nn import functional as F
from data import source_tensors
from train import setup,build,scores,statistics
from native_models import KerasAdam,length_cis

PLAN=EVIDENCE/'FCN_SOURCE_PROBE_REGISTRATION.json'


def register():
    if PLAN.exists():
        plan=read(PLAN)
        for path,checksum in plan['code_sha256'].items():
            if digest(path)!=checksum:
                raise ValueError('Source diagnostic code changed')
        return plan
    jobs=[dict(id=f'FCN_source_probe_lr{lr:g}_s{seed}',dataset='TIFS22',fold=0,seed=seed,method='Shen-Length-Versatile-CNN',lr=lr,epochs=5,batch=32) for lr in (.001,.0001) for seed in (5101,5102,5103)]
    plan=dict(time=now(),status='FROZEN_BEFORE_SOURCE_PROBE',reason='All three original TIFS22 FCN seeds remain at10% source validation; sealed features/CE gradients are near zero. Compare only learning rate with identical starts, batches, AWGN, architecture and source roles.',jobs=jobs,counts_toward_family_qualification=False,target_access_allowed=False,diagnostic_epochs_not_sufficient_convergence=True,required_next_step='Complete separately registered full cohorts if a source-only repair is justified; preserve all original failures',code_sha256={str(path):digest(path) for path in (Path(__file__),HERE/'train.py',HERE/'data.py',HERE/'native_models.py',HERE/'shen_tifs22_native.py',HERE/'audit_common.py')})
    immutable(PLAN,plan)
    return plan


def fit(job):
    folder=EXEC/'source_probes'/job['id']
    marker=folder/'COMPLETE.json'
    if marker.exists():
        for name,checksum in read(marker)['sealed_sha256'].items():
            if digest(folder/name)!=checksum:
                raise ValueError('Source probe changed')
        return
    folder.mkdir(parents=True,exist_ok=True)
    source,manifest=source_tensors(job)
    setup(job['seed'])
    model=build(job).cuda().train()
    optimizer=KerasAdam(model.parameters(),lr=job['lr'])
    order=torch.Generator(device='cuda').manual_seed(job['seed']+1)
    noise=torch.Generator(device='cuda').manual_seed(job['seed']+2)
    train,valid=source['train'],source['validation']
    history=[]
    config=dict(job=job,registration_sha256=digest(PLAN),source_manifest_sha256=digest(manifest))
    write(folder/'config.json',config)
    for epoch in range(1,job['epochs']+1):
        model.train()
        losses=[]
        for indices in torch.randperm(len(train['y']),device='cuda',generator=order).split(job['batch']):
            x,y=train['x'][indices],train['labels'][indices]
            snr=39*torch.rand((len(x),1,1),device='cuda',generator=noise)
            scale=((x[:,0].square()+x[:,1].square()).mean(-1)[:,None,None]/(2*10**(snr/10))).sqrt()
            noisy=x+scale*torch.randn(x.shape,device='cuda',generator=noise)
            loss=F.cross_entropy(model(length_cis(noisy)),y)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite probe loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        with torch.inference_mode():
            logits=scores(model,job,valid['x'])
            stats=statistics(valid['y'],logits.argmax(1).cpu().numpy(),10)
            ce=float(F.cross_entropy(logits,valid['labels']))
        history.append(dict(epoch=epoch,actual_updates=epoch*math.ceil(len(train['y'])/32),train_objective=float(np.mean(losses)),source_validation_CE=ce,source_validation_accuracy_pct=stats['accuracy_pct'],minimum_class_recall=stats['minimum_class_recall']))
        write_csv(folder/'history.csv',history)
        atomic_torch(folder/'model.pt',cpu_state(model))
        write(EXEC/'FCN_PROBE_STATUS.json',dict(time=now(),phase='SOURCE_ONLY_DIAGNOSTIC',pid=os.getpid(),job_id=job['id'],epoch=epoch,source_accuracy_pct=stats['accuracy_pct']))
        print(job['id'],epoch,'source',stats['accuracy_pct'],'loss',ce,flush=True)
    np.savez_compressed(folder/'source_predictions.npz',y=valid['y'],pred=logits.argmax(1).cpu().numpy(),ids=valid['ids'],rx=valid['rx'])
    write(marker,dict(status='DIAGNOSTIC_COMPLETE_NOT_A_QUALIFIED_FIT',job=job,validation=stats,actual_updates=history[-1]['actual_updates'],no_target_access=True,sealed_sha256={name:digest(folder/name) for name in ('config.json','model.pt','history.csv','source_predictions.npz')}))
    del model,optimizer,source,train,valid,logits
    torch.cuda.empty_cache()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--register-only',action='store_true')
    args=parser.parse_args()
    plan=register()
    if args.register_only:
        return
    records=[]
    for job in plan['jobs']:
        fit(job)
        record=read(EXEC/'source_probes'/job['id']/'COMPLETE.json')
        records.append(dict(job_id=job['id'],seed=job['seed'],learning_rate=job['lr'],source_accuracy_pct=record['validation']['accuracy_pct'],source_macro_f1_pct=record['validation']['macro_f1_pct'],actual_updates=record['actual_updates'],evidence=str(EXEC/'source_probes'/job['id']/'COMPLETE.json')))
    write_csv(RESULTS/'FCN_SOURCE_LR_PROBE.csv',records)
    write(EXEC/'FCN_PROBE_STATUS.json',dict(time=now(),phase='SOURCE_DIAGNOSTIC_COMPLETE',pid=os.getpid(),scientific_acceptance_complete=False))


if __name__=='__main__':
    main()
