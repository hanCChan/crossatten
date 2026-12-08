"""Corrected Cai native/benchmark training, including both invariant feature losses."""
from audit_common import *
import math
import time
import numpy as np
import torch
from torch.nn import functional as F
from cai_models import Teacher,Student,phase,objective,materialize
from cai_data import CAI_REG,NATIVE_MANIFEST,source as source_arrays
from train import setup,statistics


def verify():
    registration=read(CAI_REG)
    for path,expected in registration['code_sha256'].items():
        if digest(path)!=expected:
            raise PermissionError('Cai scientific code changed after registration: '+path)
    if digest(FINAL_CONFIG)!=registration['frozen_HStem_config_sha256']:
        raise PermissionError('Frozen HStem changed')
    if digest(NATIVE_MANIFEST)!=registration['native_source_manifest_sha256']:
        raise PermissionError('Frozen native source roles changed')
    return registration


@torch.inference_mode()
def outputs(model,x,batch=256):
    model.eval()
    features=[]
    logits=[]
    for block in x.split(batch):
        feature,score=model(block)
        features.append(feature)
        logits.append(score)
    return torch.cat(features),torch.cat(logits)


def source_diagnostics(model,x,y,classes):
    _,logits=outputs(model,x)
    stats=statistics(y.cpu().numpy(),logits.argmax(1).cpu().numpy(),classes)
    return stats,float(F.cross_entropy(logits,y))


def _save_resume(path,config,model,optimizer,order,history,best,best_accuracy,best_epoch):
    atomic_torch(path,dict(config=config,model=cpu_state(model),optimizer=optimizer.state_dict(),order=order.get_state(),torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state_all(),history=history,best=best,best_accuracy=best_accuracy,best_epoch=best_epoch))


def _restore(path,config,model,optimizer,order):
    if not path.exists():
        return [],None,-1.,0
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state['config']!=config:
        raise ValueError('Cai stage resume scope differs')
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    order.set_state(state['order'])
    torch.set_rng_state(state['torch_cpu'])
    torch.cuda.set_rng_state_all(state['torch_cuda'])
    return state['history'],state['best'],state['best_accuracy'],state['best_epoch']


def train_stage(job,arrays,manifest,stage,teacher_features=None):
    verify()
    folder=RUNS/job['id']/stage
    folder.mkdir(parents=True,exist_ok=True)
    complete=folder/'result.json'
    if complete.exists():
        result=read(complete)
        for name,expected in result['sealed_sha256'].items():
            if digest(folder/name)!=expected:
                raise ValueError('Cai completed stage changed')
        return result
    is_teacher=stage=='teacher'
    setup(job['seed']+(0 if is_teacher else 69000))
    classes=10 if job['dataset']=='ManyRx' else 6
    model=materialize(Teacher(classes) if is_teacher else Student(classes),teacher=is_teacher,device='cuda')
    train_x,valid_x=arrays['train']['x'],arrays['validation']['x']
    train_y,valid_y=arrays['train']['labels'],arrays['validation']['labels']
    if is_teacher:
        train_x=torch.cat([phase(block) for block in train_x.split(512)])
        valid_x=torch.cat([phase(block) for block in valid_x.split(512)])
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=0.)
    order=torch.Generator(device='cuda').manual_seed(job['seed']+(1 if is_teacher else 69001))
    config=dict(job=job,stage=stage,epochs=100,registration_sha256=digest(CAI_REG),source_manifest_sha256=digest(manifest),parameters=sum(parameter.numel() for parameter in model.parameters()),selection='last maximum source-validation accuracy' if is_teacher else 'earliest strict maximum source-validation accuracy',teacher_model_sha256=None if is_teacher else digest(RUNS/job['id']/'teacher/model.pt'))
    if not (folder/'config.json').exists():
        write(folder/'config.json',config)
    history,best,best_accuracy,best_epoch=_restore(folder/'resume.pt',config,model,optimizer,order)
    domains=sorted(np.unique(arrays['train']['rx']).tolist())
    pools=[np.flatnonzero(arrays['train']['rx']==rx) for rx in domains]
    if not is_teacher and len(domains)<2:
        raise ValueError('Do not remove cross-receiver alignment for single-source data')
    steps=math.ceil(len(train_y)/32) if is_teacher else math.ceil(max(map(len,pools))/job['per_receiver_batch'])
    for epoch in range(len(history)+1,101):
        started=time.perf_counter()
        model.train()
        totals=np.zeros(4)
        exposures=0
        if is_teacher:
            batches=torch.randperm(len(train_y),device='cuda',generator=order).split(32)
        else:
            shuffled=[pool[torch.randperm(len(pool),device='cuda',generator=order).cpu().numpy()] for pool in pools]
            batch=job['per_receiver_batch']
            batches=[np.concatenate([pool[(np.arange(batch)+step*batch)%len(pool)] for pool in shuffled]) for step in range(steps)]
        for indices in batches:
            features,logits=model(train_x[indices])
            if is_teacher:
                loss=F.cross_entropy(logits,train_y[indices])
                parts=(loss,loss*0,loss*0)
            else:
                loss,parts=objective(features,logits,teacher_features[indices],train_y[indices],len(domains),job['per_receiver_batch'],job['lambda'],job['beta'])
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite Cai '+stage+' objective')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            totals+=np.array([float(loss.detach()),*[float(value.detach()) for value in parts]])*len(indices)
            exposures+=len(indices)
        stats,ce=source_diagnostics(model,valid_x,valid_y,classes)
        accuracy=stats['accuracy_pct']
        improved=accuracy>=best_accuracy if is_teacher else accuracy>best_accuracy
        if improved:
            best,best_accuracy,best_epoch=cpu_state(model),accuracy,epoch
        history.append(dict(epoch=epoch,updates=epoch*steps,train_objective=float(totals[0]/exposures),train_CE=float(totals[1]/exposures),train_KD=float(totals[2]/exposures),train_CORAL=float(totals[3]/exposures),source_validation_objective=ce,source_validation_accuracy_pct=accuracy,source_validation_macro_f1_pct=stats['macro_f1_pct'],learning_rate=.001,source_exposures=exposures,epoch_wall_seconds=time.perf_counter()-started,time=now()))
        write_csv(folder/'history.csv',history)
        _save_resume(folder/'resume.pt',config,model,optimizer,order,history,best,best_accuracy,best_epoch)
        write(EXEC/'CAI_STATUS.json',dict(time=now(),phase='CAI_SOURCE_TRAINING',pid=os.getpid(),job_id=job['id'],stage=stage,epoch=epoch,maximum_epochs=100,source_accuracy_pct=accuracy))
        if epoch==1 or epoch%10==0:
            print(now(),'CAI',job['id'],stage,epoch,'source_accuracy',accuracy,flush=True)
    model.load_state_dict(best)
    train_stats,_=source_diagnostics(model,train_x,train_y,classes)
    valid_stats,_=source_diagnostics(model,valid_x,valid_y,classes)
    _,logits=outputs(model,valid_x)
    np.savez_compressed(folder/'source_predictions.npz',y=valid_y.cpu().numpy(),pred=logits.argmax(1).cpu().numpy(),ids=arrays['validation']['ids'],rx=arrays['validation']['rx'])
    atomic_torch(folder/'model.pt',best)
    result=dict(status='COMPLETE',job=job,stage=stage,epochs_completed=100,selected_epoch=best_epoch,actual_updates=steps*100,parameters=config['parameters'],training=train_stats,validation=valid_stats,registration_sha256=digest(CAI_REG),source_learning_diagnostic=valid_stats['accuracy_pct']>=80 and valid_stats['minimum_class_recall']>=.5 and train_stats['accuracy_pct']>=90,source_only=True,sealed_sha256={name:digest(folder/name) for name in ('model.pt','history.csv','config.json','source_predictions.npz')})
    write(complete,result)
    print(now(),'CAI_STAGE_COMPLETE',job['id'],stage,valid_stats['accuracy_pct'],flush=True)
    del model,optimizer
    torch.cuda.empty_cache()
    return result


def fit(job):
    verify()
    folder=RUNS/job['id']
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():
        result=read(folder/'result.json')
        for name,expected in result['sealed_sha256'].items():
            if digest(folder/name)!=expected:
                raise ValueError('Cai sealed source fit changed')
        return result
    raw,manifest=source_arrays(job)
    arrays={role:dict(x=torch.from_numpy(block['x']).cuda(),labels=torch.from_numpy(block['y']).long().cuda(),y=block['y'],ids=block['ids'],rx=block['rx']) for role,block in raw.items()}
    del raw
    teacher_result=train_stage(job,arrays,manifest,'teacher')
    setup(job['seed'])
    classes=10 if job['dataset']=='ManyRx' else 6
    teacher=materialize(Teacher(classes),teacher=True,device='cuda')
    teacher.load_state_dict(torch.load(folder/'teacher/model.pt',map_location='cpu',weights_only=True))
    teacher.eval().requires_grad_(False)
    features=[]
    with torch.inference_mode():
        for block in arrays['train']['x'].split(256):
            features.append(teacher(phase(block))[0].detach())
    teacher_features=torch.cat(features)
    del teacher,features
    student_result=train_stage(job,arrays,manifest,'student',teacher_features)
    for name in ('model.pt','history.csv','config.json','source_predictions.npz'):
        src=folder/'student'/name
        dst=folder/name
        if not dst.exists():
            import shutil
            shutil.copyfile(src,dst)
        elif digest(dst)!=digest(src):
            raise ValueError('Preserve completed student alias')
    result=dict(status='COMPLETE',job=job,registration_sha256=digest(CAI_REG),epochs_completed=100,selected_epoch=student_result['selected_epoch'],actual_updates=teacher_result['actual_updates']+student_result['actual_updates'],parameters=student_result['parameters'],training=student_result['training'],validation=student_result['validation'],teacher_source_validation=teacher_result['validation'],G3_diagnostic_pass=bool(student_result['source_learning_diagnostic'] and teacher_result['source_learning_diagnostic']),G3_requires_curve_review=True,stop_reason='NATIVE_FIXED100',no_target_access=True,stage_result_sha256={stage:digest(folder/stage/'result.json') for stage in ('teacher','student')},sealed_sha256={name:digest(folder/name) for name in ('model.pt','history.csv','config.json','source_predictions.npz')})
    write(folder/'result.json',result)
    del arrays,teacher_features
    torch.cuda.empty_cache()
    return result
