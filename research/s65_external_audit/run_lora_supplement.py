"""Only missing independent LoRa cohorts; source-only fixed registrations."""
from audit_common import *
import argparse
import math
import time
import traceback
import threading
import numpy as np
import torch
from torch.nn import functional as F
from data import prepare_source
from train import setup, statistics
from lora_supplement_models import build, logits, fed_augment, fed_cis, fed_loss, FED, ASK

PLAN = EVIDENCE/'LORA_SUPPLEMENT_REGISTRATION.json'


def state(phase, **fields):
    write(EXEC/'LORA_SUPPLEMENT_STATUS.json',dict(time=now(),pid=os.getpid(),phase=phase,**fields))


def verify():
    record = read(PLAN)
    for path, expected in record['scientific_code_sha256'].items():
        if digest(ROOT/path) != expected:
            raise PermissionError('Frozen supplemental scientific code changed: '+path)
    for path, expected in record['external_code_sha256'].items():
        if digest(path) != expected:
            raise PermissionError('Pinned external source changed: '+path)
    if digest(FINAL_CONFIG) != record['frozen_HStem_config_sha256']:
        raise PermissionError('Frozen HStem changed')
    return record


def register():
    if PLAN.exists():
        return verify()
    if read(EVIDENCE/'LORA_SUPPLEMENT_IMPLEMENTATION_CHECK.json')['status'] != 'PASS':
        raise PermissionError('Core adapter checks required before registration')
    jobs = []
    # Whole cohorts, no old/new seed splicing and no score-based selection.
    for method, sets in [
        ('Shen-TIFS22-Triplet-CIS',[('TMC',(0,1),(201,202,203)),('Fed_N210_to_RTL',(0,),(201,202,203)),('Fed_RTL_to_N210',(0,),(201,202,203))]),
        ('WaveMLP-LoRa-Unified',[('TIFS22',(0,),(5101,5102,5103))]),
        ('Federated-Centralized-Contrastive',[('TIFS22',(0,),(5101,5102,5103))]),
        ('ASKNet-LoRa-Paper',[('TIFS22',(0,),(5101,5102,5103)),('Fed_N210_to_RTL',(0,),(201,202,203)),('Fed_RTL_to_N210',(0,),(201,202,203)),('TMC',(0,1),(201,202,203))])]:
        for dataset, folds, seeds in sets:
            for fold in folds:
                for seed in seeds:
                    triplet = method.startswith('Shen-')
                    contrastive = method.startswith('Federated-')
                    jobs.append(dict(id=f'{method}_{dataset}_f{fold}_s{seed}',method=method,dataset=dataset,fold=fold,seed=seed,
                                     cohort=method+'_'+('Federated' if dataset.startswith('Fed_') else dataset),
                                     batch=32 if triplet else 128,epochs=1000 if triplet or contrastive else 200,
                                     patience=20 if triplet or contrastive or method.startswith('ASK') else 10,
                                     lr=.001,lr_patience=10 if triplet or contrastive or method.startswith('ASK') else 5,
                                     lr_factor=.2 if triplet else .1))
    paths = [HERE/name for name in ('run_lora_supplement.py','lora_supplement_models.py','audit_common.py','data.py','train.py','shen_tifs22_native.py','evaluate.py','wifi_models.py')]
    paths += [ROOT/'research/s61_convergence/cohort_data.py']
    external = [FED/'models.py',FED/'client.py',FED/'dataset_utils.py',FED/'main_train.py',FED/'main_test.py',ASK/'Lora/backbones/ResCISNet.py']
    external += list((ROOT/'external/WaveMLP-RFF/backbones').glob('*.py'))
    record = dict(status='FROZEN_BEFORE_OPTIMIZATION',registered_at=now(),jobs=jobs,maximum_fits=len(jobs),
                  purpose='Fill actual independent-paper-family gaps after trusted historical reuse; no publication-score gate or missing-weight-only restoration',
                  acceptance_policy_sha256=digest(EVIDENCE/'UNIFIED_PROTOCOL_ACCEPTANCE_v3.json'),
                  frozen_HStem_config_sha256=digest(FINAL_CONFIG),
                  implementation_check_sha256=digest(EVIDENCE/'LORA_SUPPLEMENT_IMPLEMENTATION_CHECK.json'),
                  source_freezes={str(path):digest(path) for path in [ROOT/'research/s53_shen_tifs2022/evidence/S53_DATA_FREEZE.json',ROOT/'research/s59_cross_hardware/evidence/S59_DATA_FREEZE.json',ROOT/'research/s58_shen_a2/evidence/S58_DATA_FREEZE.json'] if path.exists()},
                  scientific_code_sha256={path.relative_to(ROOT).as_posix():digest(path) for path in paths},
                  external_code_sha256={str(path):digest(path) for path in external},
                  triplet='Existing verified native256 CIS/RMSprop/triplet/15NN recipe unchanged; same fixed source packets, new complete TMC/Federated cohorts',
                  ASK='PaperFig5 eight256..2048 candidates, tau1; original ResCISNet and full4095mode unitary QR operator. Exact matrix association avoids dense K materialization; eval QR cached only until parameters change. Adam.001/plateau.1/10/min1e-6/pat20/200.',
                  Wave='Full8192-sample input and official complex analysis/reconstruction, patch64 stride32 width128 MLP2 dropout.5,5levels32taps; Adam.001/plateau.1/5/min1e-6/pat10/200. This is an explicit LoRa adaptation.',
                  Federated='Official centralized SimCLR encoder, NTXent cosine/.05 on two source-only same-packet channel/AWGN views; pretrain Adam.0003 then source-label fine tune encoder+128/64/10head Adam.001. Each stage max1000/pat20/plateau.1/10/min1e-6. Fixed augmented source-validation views, earliest minimum native stage loss. No external clients/pretraining or target IQ.',
                  channel_limitation='Finite5tap8tone Jakes endpoint approximation,50% multipath and0..79dB AWGN; not pyphysim numerical identity.',
                  stopping_policy='Finite predeclared cohorts and native budgets only; no target-directed LR grids. All source failures/seeds and interruptions retained.',
                  target_policy='Complete method/dataset cohort across all seeds/directions sealed before historical targets; protected RX never opened',
                  hardware='One local RTX4060; wait for registered Cai worker before using GPU',
                  precision='FP32/complex64, TF32 disabled; warn-only deterministic algorithms, no claim of bit-exact GPU determinism')
    immutable(PLAN,record)
    print('Registered',len(jobs),'missing-family LoRa fits; no optimization yet',flush=True)
    return record


@torch.inference_mode()
def predict(model, job, x):
    model.eval()
    return torch.cat([logits(model,job,torch.from_numpy(np.ascontiguousarray(part)).cuda()).cpu() for part in np.array_split(x,max(1,math.ceil(len(x)/128)))])


def fit(job):
    verify()
    folder = RUNS/job['id']
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():
        record=read(folder/'result.json')
        if record['registration_sha256']!=digest(PLAN) or record['job']!=job:
            raise ValueError('Existing supplemental fit belongs to another plan')
        for name, expected in record['sealed_sha256'].items():
            if digest(folder/name)!=expected:
                raise ValueError('Preserve completed supplemental fit')
        return record
    arrays, manifest = prepare_source(job)
    setup(job['seed'])
    if job['method'].startswith('ASK'):
        with torch.device('cuda'):
            model=build(job)
    else:
        model=build(job).cuda()
    config=dict(job=job,registration_sha256=digest(PLAN),source_manifest_sha256=digest(manifest),
                parameters=sum(p.numel() for p in model.parameters()),source_only=True)
    resume=folder/'resume.pt'
    history, stage_index, stage_epoch, best, best_loss, best_epoch = [],0,0,None,float('inf'),0
    contrastive=job['method'].startswith('Federated-')
    stages=('contrastive','fine_tune') if contrastive else ('classifier',)
    train_x=torch.from_numpy(arrays['train']['x']).cuda()
    train_y=torch.from_numpy(arrays['train']['y']).long().cuda()
    valid_x=torch.from_numpy(arrays['validation']['x']).cuda()
    valid_y=torch.from_numpy(arrays['validation']['y']).long().cuda()
    # Fixed independent source-validation augmentations, no target packets.
    if contrastive:
        fixed_left,fixed_right=fed_augment(valid_x),fed_augment(valid_x)
    initial_rng=(torch.get_rng_state(),torch.cuda.get_rng_state_all())
    checkpoint=torch.load(resume,map_location='cpu',weights_only=True) if resume.exists() else None
    if checkpoint:
        if checkpoint['config']!=config:
            raise ValueError('Supplemental resume configuration differs')
        model.load_state_dict(checkpoint['model'])
        history,stage_index,stage_epoch,best,best_loss,best_epoch=[checkpoint[k] for k in ('history','stage_index','stage_epoch','best','best_loss','best_epoch')]
        torch.set_rng_state(checkpoint['torch_cpu'])
        torch.cuda.set_rng_state_all(checkpoint['torch_cuda'])
    else:
        write(folder/'config.json',config)
    started=time.perf_counter()
    for stage_number in range(stage_index,len(stages)):
        stage=stages[stage_number]
        parameters=model.encoder.parameters() if stage=='contrastive' else model.parameters()
        optimizer=torch.optim.Adam(parameters,lr=.0003 if stage=='contrastive' else job['lr'],weight_decay=0)
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=job['lr_factor'],patience=job['lr_patience'],min_lr=1e-6)
        if checkpoint and stage_number==stage_index:
            optimizer.load_state_dict(checkpoint['optimizer'])
            scheduler.load_state_dict(checkpoint['scheduler'])
            checkpoint=None
        elif stage_number!=stage_index:
            stage_epoch,best,best_loss,best_epoch=0,None,float('inf'),0
        for epoch in range(stage_epoch+1,job['epochs']+1):
            if epoch>1 and epoch-1-best_epoch>=job['patience']:
                break
            began=time.perf_counter()
            model.train()
            order=torch.randperm(len(train_y),device='cuda')
            values=[]
            for indices in order.split(job['batch']):
                if stage=='contrastive' and len(indices)<2:
                    continue
                x,y=train_x[indices],train_y[indices]
                optimizer.zero_grad(set_to_none=True)
                if stage=='contrastive':
                    loss=fed_loss(model.encoder(fed_cis(fed_augment(x))),model.encoder(fed_cis(fed_augment(x))))
                else:
                    loss=F.cross_entropy(logits(model,job,fed_augment(x) if stage=='fine_tune' else x),y)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite source objective')
                loss.backward()
                optimizer.step()
                values.append(float(loss.detach()))
            model.eval()
            with torch.inference_mode():
                losses=[]
                for offset in range(0,len(valid_y),job['batch']):
                    section=slice(offset,offset+job['batch'])
                    if stage=='contrastive':
                        if len(valid_y[section])<2:continue
                        loss=fed_loss(model.encoder(fed_cis(fixed_left[section])),model.encoder(fed_cis(fixed_right[section])))
                    else:
                        loss=F.cross_entropy(logits(model,job,fixed_left[section] if stage=='fine_tune' else valid_x[section]),valid_y[section])
                    losses.append((float(loss),len(valid_y[section])))
                validation_loss=sum(loss*n for loss,n in losses)/sum(n for _,n in losses)
            if validation_loss<best_loss:
                best,best_loss,best_epoch=cpu_state(model),validation_loss,epoch
            scheduler.step(validation_loss)
            history.append(dict(epoch=len(history)+1,stage=stage,stage_epoch=epoch,train_objective=float(np.mean(values)),
                                source_validation_objective=validation_loss,learning_rate=optimizer.param_groups[0]['lr'],
                                selected_epoch_so_far=best_epoch,epoch_wall_seconds=time.perf_counter()-began,time=now()))
            write_csv(folder/'history.csv',history)
            atomic_torch(resume,dict(config=config,model=cpu_state(model),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                                    history=history,stage_index=stage_number,stage_epoch=epoch,best=best,best_loss=best_loss,best_epoch=best_epoch,
                                    torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state_all()))
            state('SOURCE_TRAINING',job_id=job['id'],stage=stage,epoch=epoch,maximum_epochs=job['epochs'],source_validation_objective=validation_loss)
            if epoch==1 or epoch%10==0:
                print(now(),job['id'],stage,epoch,'source_loss',validation_loss,flush=True)
        model.load_state_dict(best)
        atomic_torch(folder/('stage_'+stage+'.pt'),best)
        stage_epoch=0
    prediction=predict(model,job,arrays['validation']['x']).argmax(1).numpy()
    train_prediction=predict(model,job,arrays['train']['x']).argmax(1).numpy()
    valid_stats=statistics(arrays['validation']['y'],prediction,10)
    train_stats=statistics(arrays['train']['y'],train_prediction,10)
    atomic_torch(folder/'model.pt',cpu_state(model))
    np.savez_compressed(folder/'source_predictions.npz',y=arrays['validation']['y'],pred=prediction,ids=arrays['validation']['ids'],rx=arrays['validation']['rx'])
    result=dict(status='COMPLETE',job=job,registration_sha256=digest(PLAN),epochs_completed=len(history),selected_epoch=best_epoch,
                selected_source_objective=best_loss,parameters=config['parameters'],training=train_stats,validation=valid_stats,
                stop_reason='NATIVE_PATIENCE' if history[-1]['stage_epoch']<job['epochs'] else 'NATIVE_MAXIMUM',
                G3_diagnostic_pass=bool(valid_stats['accuracy_pct']>15 and valid_stats['dominant_fraction']<.95),
                stages=stages,no_target_access=True,current_process_wall_seconds=time.perf_counter()-started,
                sealed_sha256={p.name:digest(p) for p in [folder/name for name in ('model.pt','history.csv','config.json','source_predictions.npz')]+list(folder.glob('stage_*.pt'))})
    write(folder/'result.json',result)
    print(now(),'SOURCE_FIT_COMPLETE',job['id'],valid_stats,flush=True)
    return result


def install_adapters():
    import train as native_train
    import evaluate as native_evaluate
    native_train.REGISTRATION=PLAN
    native_train.verify_registration=verify
    native_train.status=state
    native_evaluate.verify_registration=verify
    native_evaluate.build=build
    original_predict=native_evaluate.predict
    def target_predict(model,job,x,classifier=None):
        if job['method']=='Shen-TIFS22-Triplet-CIS':
            return original_predict(model,job,x,classifier)
        return predict(model,job,x).softmax(1).numpy()
    native_evaluate.predict=target_predict
    return native_train,native_evaluate


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--register-only',action='store_true')
    parser.add_argument('--watch-cai',action='store_true')
    args=parser.parse_args()
    plan=register()
    if args.register_only:return
    from run_queue import exclusive
    with exclusive():
        sys.path.insert(0,str(ROOT/'research/s62_queue_review'))
        import keep_awake
        threading.Thread(target=keep_awake.main,args=(os.getpid(),),daemon=True).start()
        if args.watch_cai:
            from finish_run import running
            while (EXEC/'CAI_STATUS.json').exists() and running(read(EXEC/'CAI_STATUS.json').get('pid')):
                state('WAITING_FOR_CAI_LOCAL_GPU')
                time.sleep(30)
        native_train,native_evaluate=install_adapters()
        failures=[]
        for job in plan['jobs']:
            try:
                state('PREPARING_SOURCE',job_id=job['id'])
                native_train.train(job) if job['method']=='Shen-TIFS22-Triplet-CIS' else fit(job)
                cohort=[j for j in plan['jobs'] if j['cohort']==job['cohort']]
                if job==cohort[-1] and all((RUNS/j['id']/'result.json').exists() for j in cohort):
                    native_evaluate.evaluate(job['cohort'])
            except Exception:
                failure=dict(time=now(),job=job,traceback=traceback.format_exc())
                failures.append(failure)
                write(EXEC/'lora_supplement_failures'/(job['id']+'.json'),failure)
                print('SUPPLEMENT_FIT_FAILED',job['id'],failure['traceback'],flush=True)
            finally:
                torch.cuda.empty_cache()
        from export import export
        export()
        state('REGISTERED_LORA_SUPPLEMENT_FINISHED',fits_complete=sum((RUNS/j['id']/'result.json').exists() for j in plan['jobs']),
              fits_registered=len(plan['jobs']),failures=len(failures),scientific_acceptance_complete=False)


if __name__=='__main__':
    main()
