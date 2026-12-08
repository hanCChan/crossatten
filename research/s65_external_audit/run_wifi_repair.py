"""Restore missing local weights with complete, frozen official WiSig cohorts."""
from audit_common import *
import argparse
import math
import time
import traceback
import threading
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from wifi_models import build,logits,native_ask_functions,ASK,WAVE
from data import prepare_source
from train import setup,statistics

PLAN=EVIDENCE/'WIFI_REPAIR_REGISTRATION.json'
PUBLISHED={'ASKNet-PaperNative':{'ManySig':[93.47,89.53,95.33,95.06],'ManyRx':[89.47,88.89,92.18,83.58]},'WaveMLP-PaperNative':{'ManySig':[90.86,89.64,95.97,96.03],'ManyRx':[88.57,88.06,91.92,86.16]}}


def verify():
    plan=read(PLAN)
    for path,checksum in plan['code_sha256'].items():
        if digest(path)!=checksum:
            raise PermissionError('Official WiSig repair code changed after registration: '+path)
    if digest(FINAL_CONFIG)!=plan['frozen_HStem_config_sha256']:
        raise PermissionError('Frozen HStem changed')
    if digest(ROOT/'research/s61_convergence/evidence/WISIG_ALIGNED_SPLITS.json')!=plan['source_alignment_sha256']:
        raise PermissionError('Frozen source packet alignment changed')
    if digest(EVIDENCE/'WIFI_OFFICIAL_IMPLEMENTATION_CHECK.json')!=plan['implementation_check_sha256']:
        raise PermissionError('Pre-training implementation evidence changed')
    return plan


def register():
    if PLAN.exists():
        return verify()
    check=EVIDENCE/'WIFI_OFFICIAL_IMPLEMENTATION_CHECK.json'
    if read(check)['status']!='PASS_OFFICIAL_CORES_AND_PAPER_OPERATOR_CHECKS':
        raise PermissionError('Official core/operator checks required')
    paths=[HERE/name for name in ('run_wifi_repair.py','wifi_models.py','check_wifi_models.py','audit_common.py','data.py','train.py')]
    paths.extend(Path(path) for path in read(check)['code_sha256'])
    paths.extend(ROOT/'research/s61_convergence'/name for name in ('cohort_data.py','alignment.py'))
    paths=list(dict.fromkeys(paths))
    jobs=[dict(id=f'{method}_{dataset}_f{fold}_s{seed}',method=method,dataset=dataset,fold=fold,seed=seed,cohort=method+'_'+dataset) for method in PUBLISHED for dataset in ('ManySig','ManyRx') for fold in range(4) for seed in (2023,2024,2025)]
    plan=dict(status='FROZEN_BEFORE_OPTIMIZATION',time=now(),jobs=jobs,reason='Historical96 WiSig fit weights were not located at their recorded or matching local paths. Restore ASKNet and paper-native WaveMLP first; preserve all historical predictions/config variants.',implementation_check_sha256=digest(check),authority_sha256=digest(AUTHORITY),frozen_HStem_config_sha256=digest(FINAL_CONFIG),source_alignment_sha256=digest(ROOT/'research/s61_convergence/evidence/WISIG_ALIGNED_SPLITS.json'),optimizer='native Adam lr0.001 weight_decay0',batch=128,epochs=200,plateau=dict(factor=.1,patience=5,threshold=1e-4,min_lr=1e-6),early_stop=10,checkpoint='strict minimum clean source validation CE',precision='FP32 TF32off; CPU DataLoader/global Torch shuffle and CUDA Gumbel RNG preserved across resume',ASK='full LSG hard straight-through Gumbel, tau1 fixed, candidates8/16/24/32/48/64; full QR-unitary SKO; patch64 stride32 width128 expansion2',Wave='all independently learned complex analysis/synthesis filters; ManySigJ4/K16, ManyRxJ5/K32; patch64/stride32/width128; dropout0.5; wave_lr_mult1',pretraining='random initialization; author checkpoints used only for independent native validation, never for benchmark initialization',target_policy='complete12-source-fit cohort sealed before historical CR/CRD target access; retain all seeds; no target tuning',published_reference=PUBLISHED,native_reference='Compare seed2023 with published fourfold packet accuracies and also disclose RX-equal metrics;2..3pp initial diagnostic only, never a target-based seed/config filter',code_sha256={str(path):digest(path) for path in paths})
    immutable(PLAN,plan)
    print('Registered48 official WiSig source fits; no optimizer updates yet',flush=True)
    return plan


class LogitsModel(nn.Module):
    def __init__(self,core,job):
        super().__init__()
        self.core=core
        self.job=job
    def forward(self,x):
        return logits(self.core,self.job,x)


@torch.inference_mode()
def predict(model,job,x):
    model.eval()
    return torch.cat([logits(model,job,torch.from_numpy(np.ascontiguousarray(block)).cuda()).cpu() for block in np.array_split(x,max(1,math.ceil(len(x)/128)))])


def fit(job):
    verify()
    folder=RUNS/job['id']
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():
        result=read(folder/'result.json')
        if result['registration_sha256']!=digest(PLAN):
            raise ValueError('WiSig completed fit scope differs')
        for name,checksum in result['sealed_sha256'].items():
            if digest(folder/name)!=checksum:
                raise ValueError('Completed WiSig fit changed')
        return result
    arrays,manifest=prepare_source(job)
    setup(job['seed'])
    loaders={role:DataLoader(TensorDataset(torch.from_numpy(block['x']),torch.from_numpy(block['y']).long()),batch_size=128,shuffle=role=='train',drop_last=False,num_workers=0) for role,block in arrays.items()}
    model=build(job).cuda()
    wrapped=LogitsModel(model,job)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=0)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=.1,patience=5,min_lr=1e-6)
    native=native_ask_functions()
    criterion=nn.CrossEntropyLoss().cuda()
    config=dict(job=job,registration_sha256=digest(PLAN),source_manifest_sha256=digest(manifest),parameters=sum(p.numel() for p in model.parameters()),source_only=True)
    history,best,best_loss,best_epoch=[],None,float('inf'),0
    resume=folder/'resume.pt'
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=True)
        if state['config']!=config:
            raise ValueError('WiSig resume scope differs')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        torch.set_rng_state(state['torch_cpu'])
        torch.cuda.set_rng_state_all(state['torch_cuda'])
        history,best,best_loss,best_epoch=[state[key] for key in ('history','best','best_loss','best_epoch')]
        del state
    else:
        write(folder/'config.json',config)
    steps=math.ceil(len(arrays['train']['y'])/128)
    for epoch in range(len(history)+1,201):
        if epoch>1 and epoch-1-best_epoch>=10:
            break
        started=time.perf_counter()
        loss,training_accuracy=native.train_epoch(wrapped,criterion,loaders['train'],optimizer,epoch,'cuda',grad_clip=None)
        validation_loss,validation_accuracy=native.evaluate_epoch(wrapped,criterion,loaders['validation'],epoch,'cuda')
        if not math.isfinite(loss) or not math.isfinite(validation_loss):
            raise FloatingPointError('Nonfinite native WiSig objective')
        scheduler.step(validation_loss)
        if validation_loss<best_loss:
            best,best_loss,best_epoch=cpu_state(model),validation_loss,epoch
        k=native.get_k_stats(model) if job['method'].startswith('ASKNet') else (None,None,None)
        history.append(dict(epoch=epoch,updates=epoch*steps,train_objective=loss,source_validation_objective=validation_loss,training_accuracy_pct=training_accuracy,source_validation_accuracy_pct=validation_accuracy,learning_rate=optimizer.param_groups[0]['lr'],argmax_k=k[0],soft_k=k[1],top_probability=k[2],epoch_wall_seconds=time.perf_counter()-started,time=now()))
        write_csv(folder/'history.csv',history)
        atomic_torch(resume,dict(config=config,model=cpu_state(model),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state_all(),history=history,best=best,best_loss=best_loss,best_epoch=best_epoch))
        write(EXEC/'WIFI_STATUS.json',dict(time=now(),phase='OFFICIAL_WIFI_SOURCE_TRAINING',pid=os.getpid(),job_id=job['id'],epoch=epoch,maximum_epochs=200,source_accuracy_pct=validation_accuracy))
    model.load_state_dict(best)
    classes=10 if job['dataset']=='ManyRx' else 6
    va=predict(model,job,arrays['validation']['x'])
    tr=predict(model,job,arrays['train']['x'])
    valid_stats=statistics(arrays['validation']['y'],va.argmax(1).numpy(),classes)
    train_stats=statistics(arrays['train']['y'],tr.argmax(1).numpy(),classes)
    np.savez_compressed(folder/'source_predictions.npz',y=arrays['validation']['y'],pred=va.argmax(1).numpy(),ids=arrays['validation']['ids'],rx=arrays['validation']['rx'])
    atomic_torch(folder/'model.pt',best)
    result=dict(status='COMPLETE',job=job,registration_sha256=digest(PLAN),epochs_completed=len(history),selected_epoch=best_epoch,selected_source_objective=best_loss,actual_updates=steps*len(history),parameters=config['parameters'],training=train_stats,validation=valid_stats,G3_diagnostic_pass=valid_stats['accuracy_pct']>=80 and valid_stats['minimum_class_recall']>=.5 and train_stats['accuracy_pct']>=90 and valid_stats['dominant_fraction']<.5,G3_requires_curve_review=True,stop_reason='NATIVE_PATIENCE' if len(history)<200 else 'NATIVE_MAXIMUM',no_target_access=True,sealed_sha256={name:digest(folder/name) for name in ('model.pt','history.csv','config.json','source_predictions.npz')})
    write(folder/'result.json',result)
    print(now(),'OFFICIAL_WIFI_FIT_COMPLETE',job['id'],valid_stats['accuracy_pct'],flush=True)
    del model,wrapped,optimizer,arrays,tr,va
    torch.cuda.empty_cache()
    return result


def evaluate(cohort):
    jobs=[job for job in verify()['jobs'] if job['cohort']==cohort]
    for job in jobs:
        result=read(RUNS/job['id']/'result.json')
        if result['registration_sha256']!=digest(PLAN):
            raise ValueError('WiSig source seal differs')
        for name,checksum in result['sealed_sha256'].items():
            if digest(RUNS/job['id']/name)!=checksum:
                raise ValueError('WiSig sealed source artifact changed')
    seal=EVIDENCE/'seals'/(cohort+'.json')
    immutable(seal,dict(status='ALL_COMPLETE',registration_sha256=digest(PLAN),jobs=[job['id'] for job in jobs],result_sha256={job['id']:digest(RUNS/job['id']/'result.json') for job in jobs}))
    folder=RESULTS/'predictions'/cohort
    folder.mkdir(parents=True,exist_ok=True)
    marker=folder/'COMPLETE.json'
    if marker.exists():
        for name,checksum in read(marker)['files_sha256'].items():
            if digest(folder/name)!=checksum:
                raise ValueError('Preserve WiSig target predictions')
        return
    rows=[]
    for job in jobs:
        model=build(job).cuda().eval()
        model.load_state_dict(torch.load(RUNS/job['id']/'model.pt',map_location='cpu',weights_only=True))
        raw=legacy_data().target(job['dataset'],job['fold'],seal)
        for task,block in raw.items():
            probabilities=predict(model,job,block['x']).softmax(1).numpy()
            prediction=probabilities.argmax(1)
            name=job['id']+'_'+task+'.npz'
            np.savez_compressed(folder/name,probabilities=probabilities,pred=prediction,y=block['y'],ids=block['ids'],rx=block['rx'])
            for rx in np.unique(block['rx']):
                use=block['rx']==rx
                rows.append(dict(dataset=job['dataset'],direction='',method=job['method'],fold=job['fold'],seed=job['seed'],task=task,rx=int(rx),packets=int(use.sum()),job_id=job['id'],source_diagnostic_pass=read(RUNS/job['id']/'result.json')['G3_diagnostic_pass'],prediction_file=name,**statistics(block['y'][use],prediction[use],10 if job['dataset']=='ManyRx' else 6)))
        del model,raw
        torch.cuda.empty_cache()
    write_csv(folder/'PER_RX_METRICS.csv',rows)
    immutable(marker,dict(status='COMPLETE',source_seal_sha256=digest(seal),all_fixed_source_seeds_and_folds=True,files_sha256={path.name:digest(path) for path in folder.iterdir() if path.suffix in ('.csv','.npz')}))
    comparisons=[]
    for fold in range(4):
        selected=[row for row in rows if row['seed']==2023 and row['fold']==fold and row['task']=='CRD']
        packet=sum(row['accuracy_pct']*row['packets'] for row in selected)/sum(row['packets'] for row in selected)
        original=PUBLISHED[jobs[0]['method']][jobs[0]['dataset']][fold]
        comparisons.append(dict(method=jobs[0]['method'],dataset=jobs[0]['dataset'],fold=fold,seed=2023,published_packet_accuracy_pct=original,reproduced_packet_accuracy_pct=packet,reproduced_RX_equal_accuracy_pct=float(np.mean([row['accuracy_pct'] for row in selected])),difference_pp=packet-original,diagnostic_reference_pp=3,target_selection=False))
    write_csv(folder/'NATIVE_REFERENCE_COMPARISON.csv',comparisons)
    write(EVIDENCE/(cohort+'_NATIVE_REVIEW.json'),dict(status='REPRESENTATIVE_NATIVE_PROTOCOL_EVALUATED_REVIEW_REQUIRED',comparison_file=str(folder/'NATIVE_REFERENCE_COMPARISON.csv'),reference_is_diagnostic_not_a_filter=True,source_cohort_sealed_before_target=True,hyperparameters_unchanged=True))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--register-only',action='store_true')
    args=parser.parse_args()
    plan=register()
    if args.register_only:
        return
    import msvcrt
    with (EXEC/'wifi_repair.lock').open('a+b') as lock:
        if lock.seek(0,2)==0:
            lock.write(b'0')
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        sys.path.insert(0,str(ROOT/'research/s62_queue_review'))
        import keep_awake
        keep_awake.EXEC=EXEC/'wifi_keep_awake'
        threading.Thread(target=keep_awake.main,args=(os.getpid(),),daemon=True).start()
        failures=[]
        for job in plan['jobs']:
            write(EXEC/'WIFI_STATUS.json',dict(time=now(),phase='OFFICIAL_WIFI_PREPARING_SOURCE',pid=os.getpid(),job_id=job['id']))
            try:
                fit(job)
            except Exception:
                failures.append(job['id'])
                write(EXEC/'wifi_failures'/(job['id']+'.json'),dict(time=now(),job=job,traceback=traceback.format_exc()))
                print('OFFICIAL_WIFI_FAILED',job['id'],traceback.format_exc(),flush=True)
            finally:
                torch.cuda.empty_cache()
            cohort_jobs=[item for item in plan['jobs'] if item['cohort']==job['cohort']]
            if job==cohort_jobs[-1] and all((RUNS/item['id']/'result.json').exists() for item in cohort_jobs):
                try:
                    evaluate(job['cohort'])
                except Exception:
                    failures.append(job['cohort'])
                    write(EXEC/'wifi_failures'/(job['cohort']+'_target.json'),dict(time=now(),traceback=traceback.format_exc()))
                    print('OFFICIAL_WIFI_EVALUATION_FAILED',traceback.format_exc(),flush=True)
        write(EXEC/'WIFI_STATUS.json',dict(time=now(),phase='OFFICIAL_WIFI_QUEUE_FINISHED_ACCEPTANCE_SEPARATE',pid=os.getpid(),registered=48,completed=sum((RUNS/job['id']/'result.json').exists() for job in plan['jobs']),failures=failures,scientific_acceptance_complete=False))


if __name__=='__main__':
    main()
