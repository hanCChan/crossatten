"""Ma VII-A from-scratch repair: select/schedule on CE+NT-Xent, not CE alone.

The local paper-derived 13.94M-parameter network is retained. No claim of
author-code parity is made when the authors' implementation is unavailable.
"""
from audit_common import *
import importlib.util
import math
import time
import numpy as np
import torch
from torch.nn import functional as F
from data import prepare_source
from train import setup, statistics

MA_REG = EVIDENCE/'MA_REPAIR_REGISTRATION.json'
MODEL_SOURCE = ROOT/'research/s42_lora_baselines/siamese.py'


def implementation():
    sys.path.insert(0,str(ROOT/'lib'))
    spec = importlib.util.spec_from_file_location('_s65_ma_paper_implementation',MODEL_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@torch.inference_mode()
def clean_logits(model, module, x):
    model.eval()
    return torch.cat([model(module.spectrum(torch.complex(block[:,0],block[:,1])))[0] for block in x.split(128)])


def engineering():
    from scipy.signal import stft
    from scipy.special import logsumexp
    setup(65067)
    module = implementation()
    x = torch.randn(3,8192,device='cuda',dtype=torch.complex64)
    actual = module.spectrum(x).cpu().numpy()
    values = x.cpu().numpy()
    values = values/np.sqrt(np.mean(np.abs(values)**2,axis=1,keepdims=True))
    reference = []
    for packet in values:
        _,_,spectrum = stft(packet,window='boxcar',nperseg=128,noverlap=64,nfft=128,return_onesided=False,padded=False,boundary=None)
        bins = np.concatenate((spectrum[-26:],spectrum[:26]),axis=0)
        reference.append(np.log(np.maximum(np.abs(bins),1e-6)))
    error = float(np.max(np.abs(actual-np.stack(reference)[:,None])))
    assert error < 1e-4
    z = np.random.default_rng(67).normal(size=(8,5)).astype(np.float64)
    logits = np.random.default_rng(68).normal(size=(8,10)).astype(np.float64)
    labels = np.tile(np.arange(4,dtype=np.int64),2)
    zn = z/np.linalg.norm(z,axis=1,keepdims=True)
    similarities = zn@zn.T/.05
    np.fill_diagonal(similarities,-np.inf)
    expected = np.mean(logsumexp(logits,axis=1)-logits[np.arange(8),labels])+np.mean(logsumexp(similarities,axis=1)-similarities[np.arange(8),(np.arange(8)+4)%8])
    loss = module.pair_loss(torch.from_numpy(logits).cuda(),torch.from_numpy(z).cuda(),torch.from_numpy(labels).cuda())
    loss_error = abs(float(loss)-expected)
    assert loss_error < 5e-6
    model = module.SpecSiamese().cuda()
    count = sum(parameter.numel() for parameter in model.parameters())
    assert round(count/1e6,2)==13.94
    channel = module.Channel('cuda')
    generator = torch.Generator(device='cuda').manual_seed(65067)
    raw = torch.randn(4,2,8192,device='cuda')
    z = torch.complex(raw[:,0],raw[:,1])
    pairs = channel(torch.cat((z,z)),generator)
    output, embedding = model(module.spectrum(pairs))
    objective = module.pair_loss(output,embedding,torch.arange(4,device='cuda').repeat(2))
    objective.backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    record = dict(status='PASS_PAPER_DERIVED_OPERATORS',time=now(),paper_URL='https://arxiv.org/html/2512.12070v1',paper_sections=['IV-B','IV-C','IV-D','VI-C','VII-A','Table II'],spectrogram_shape=list(actual.shape),spectrogram_scipy_error=error,CE_NTXent_numpy_error=loss_error,parameters=count,published_parameter_millions=13.94,shared_single_network=True,finite_gradients=True,author_source_code_available=False,channel_implementation='5 fractional-delay taps; exponential PDP with specified RMS5..300ns; eight-tone Jakes endpoint interpolation over8.192ms; AWGN10..40dB',channel_limitation='finite-tap and endpoint interpolation approximate continuous TDL/Jakes; no numerical equivalence to unavailable author simulator claimed',G1_status='PARTIAL',G2_status='PENDING',scientific_IQ_loaded=False,files_sha256={str(MODEL_SOURCE):digest(MODEL_SOURCE),str(HERE/'ma_repair.py'):digest(HERE/'ma_repair.py')})
    write(EVIDENCE/'MA_IMPLEMENTATION_CHECK.json',record)
    print(json.dumps(record,ensure_ascii=False),flush=True)


def register():
    if MA_REG.exists():
        record = read(MA_REG)
        for path,expected in record['code_sha256'].items():
            if digest(path)!=expected:
                raise PermissionError('Registered Ma implementation changed')
        return record
    engineering()
    jobs = [dict(id=f'Ma-Siamese-NativeValidation_TIFS22_s{seed}',dataset='TIFS22',fold=0,seed=seed,method='Ma-Siamese-NativeValidation',batch=32,maximum_epochs=1000,patience=30,lr=.0003) for seed in (5101,5102,5103)]
    record = dict(status='FROZEN_SOURCE_ONLY_REPAIR',time=now(),jobs=jobs,authority_sha256=digest(AUTHORITY),source_freeze_sha256=digest(ROOT/'research/s53_shen_tifs2022/evidence/S53_DATA_FREEZE.json'),implementation_check_sha256=digest(EVIDENCE/'MA_IMPLEMENTATION_CHECK.json'),version='paper VII-A from scratch, no external pretraining',selection='earliest strict minimum fixed augmented source-validation CE+NT-Xent',scheduler='Adam0.0003, factor0.5 after10stale native objective epochs; early stop30;1000epoch safety limit',validation_pairs='fixed source validation packets, independently channel augmented twice; disjoint from source training IDs',positive_pairs='single RX channel-only paper VII-A experiment; two independent augmentations of the same source packet',target_policy='all3 source fits sealed before any target IQ; no target tuning',G1='partial paper-derived validation, not official-code numerical parity',G2='pending; new metrics cannot be counted as fully qualified until supporting evidence completed',code_sha256={str(path):digest(path) for path in (HERE/'ma_repair.py',MODEL_SOURCE,HERE/'data.py',HERE/'audit_common.py')},frozen_HStem_config_sha256=digest(FINAL_CONFIG))
    immutable(MA_REG,record)
    return record


def fit(job):
    registration = register()
    folder = RUNS/job['id']
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():
        result = read(folder/'result.json')
        for name,expected in result['sealed_sha256'].items():
            if digest(folder/name)!=expected:
                raise ValueError('Preserve Ma complete fit')
        return result
    raw,manifest = prepare_source(job)
    setup(job['seed'])
    module = implementation()
    model = module.SpecSiamese().cuda()
    optimizer = torch.optim.Adam(model.parameters(),lr=.0003)
    channel = module.Channel('cuda')
    order = torch.Generator(device='cuda').manual_seed(job['seed']+655000)
    noise = torch.Generator(device='cuda').manual_seed(job['seed']+656000)
    validation_noise = torch.Generator(device='cuda').manual_seed(job['seed']+657000)
    train_x = torch.from_numpy(raw['train']['x']).cuda()
    train_y = torch.from_numpy(raw['train']['y']).cuda()
    validation_x = torch.from_numpy(raw['validation']['x']).cuda()
    validation_y = torch.from_numpy(raw['validation']['y']).cuda()
    fixed_validation=[]
    with torch.inference_mode():
        for offset in range(0,len(validation_x),32):
            part=validation_x[offset:offset+32]
            z=torch.complex(part[:,0],part[:,1])
            fixed_validation.append((module.spectrum(channel(torch.cat((z,z)),validation_noise)),validation_y[offset:offset+32].repeat(2)))
    history,best,best_loss,best_epoch,lr_wait=[],None,float('inf'),0,0
    config=dict(job=job,registration_sha256=digest(MA_REG),source_manifest_sha256=digest(manifest))
    resume=folder/'resume.pt'
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=True)
        if state['config']!=config:
            raise ValueError('Ma resume scope differs')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        order.set_state(state['order'])
        noise.set_state(state['noise'])
        torch.set_rng_state(state['torch_cpu'])
        torch.cuda.set_rng_state_all(state['torch_cuda'])
        history,best,best_loss,best_epoch,lr_wait=[state[key] for key in ('history','best','best_loss','best_epoch','lr_wait')]
    else:
        write(folder/'config.json',config)
    for epoch in range(len(history)+1,1001):
        if epoch>1 and epoch-1-best_epoch>=30:
            break
        model.train()
        started=time.perf_counter()
        objectives=[]
        for indices in torch.randperm(len(train_y),device='cuda',generator=order).split(32):
            z=torch.complex(train_x[indices,0],train_x[indices,1])
            paired=channel(torch.cat((z,z)),noise)
            logits,embedding=model(module.spectrum(paired))
            objective=module.pair_loss(logits,embedding,train_y[indices].repeat(2))
            if not torch.isfinite(objective):
                raise FloatingPointError('Ma nonfinite objective')
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            optimizer.step()
            objectives.append(float(objective.detach()))
        model.eval()
        with torch.inference_mode():
            val=sum(float(module.pair_loss(*model(values),labels))*len(labels) for values,labels in fixed_validation)/(2*len(validation_y))
            clean=clean_logits(model,module,validation_x)
            ce=float(F.cross_entropy(clean,validation_y))
            accuracy=100*float((clean.argmax(1)==validation_y).float().mean())
        if val<best_loss:
            best,best_loss,best_epoch,lr_wait=cpu_state(model),val,epoch,0
        else:
            lr_wait+=1
            if lr_wait>=10:
                optimizer.param_groups[0]['lr']*=.5
                lr_wait=0
        history.append(dict(epoch=epoch,updates=epoch*math.ceil(len(train_y)/32),train_objective=float(np.mean(objectives)),native_validation_objective=val,clean_source_CE=ce,clean_source_accuracy_pct=accuracy,selected_epoch_so_far=best_epoch,lr=optimizer.param_groups[0]['lr'],wall_seconds=time.perf_counter()-started,time=now()))
        write_csv(folder/'history.csv',history)
        atomic_torch(resume,dict(config=config,model=cpu_state(model),optimizer=optimizer.state_dict(),order=order.get_state(),noise=noise.get_state(),torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state_all(),history=history,best=best,best_loss=best_loss,best_epoch=best_epoch,lr_wait=lr_wait))
        write(EXEC/'MA_STATUS.json',dict(time=now(),phase='MA_SOURCE_TRAINING',pid=os.getpid(),job_id=job['id'],epoch=epoch,source_accuracy_pct=accuracy))
        if epoch==1 or epoch%10==0:
            print(now(),'MA_SOURCE',job['seed'],epoch,'objective',val,'clean_accuracy',accuracy,flush=True)
    model.load_state_dict(best)
    validation_prediction=clean_logits(model,module,validation_x).argmax(1).cpu().numpy()
    training_prediction=clean_logits(model,module,train_x).argmax(1).cpu().numpy()
    valid_stats=statistics(raw['validation']['y'],validation_prediction,10)
    train_stats=statistics(raw['train']['y'],training_prediction,10)
    atomic_torch(folder/'model.pt',best)
    np.savez_compressed(folder/'source_predictions.npz',y=raw['validation']['y'],pred=validation_prediction,ids=raw['validation']['ids'],rx=raw['validation']['rx'])
    result=dict(status='COMPLETE',job=job,registration_sha256=digest(MA_REG),epochs_completed=len(history),selected_epoch=best_epoch,selected_source_objective=best_loss,actual_updates=math.ceil(len(train_y)/32)*len(history),parameters=sum(parameter.numel() for parameter in model.parameters()),training=train_stats,validation=valid_stats,G3_diagnostic_pass=valid_stats['accuracy_pct']>=80 and train_stats['accuracy_pct']>=90 and valid_stats['minimum_class_recall']>=.5,stop_reason='NATIVE_PATIENCE' if len(history)<1000 else 'SAFETY_MAXIMUM',G1='PARTIAL',G2='PENDING',no_target_access=True,sealed_sha256={name:digest(folder/name) for name in ('model.pt','history.csv','config.json','source_predictions.npz')})
    write(folder/'result.json',result)
    print(now(),'MA_SOURCE_COMPLETE',job['seed'],valid_stats['accuracy_pct'],flush=True)
    return result


def run():
    import traceback
    registration=register()
    failures=[]
    for job in registration['jobs']:
        try:
            fit(job)
        except Exception:
            record=dict(time=now(),job=job,traceback=traceback.format_exc())
            write(EXEC/'ma_failures'/(job['id']+'.json'),record)
            failures.append(job['id'])
            print('MA_FAILED',job['id'],record['traceback'],flush=True)
        finally:
            torch.cuda.empty_cache()
    write(EXEC/'MA_STATUS.json',dict(time=now(),phase='MA_SOURCE_QUEUE_FINISHED',completed=sum((RUNS/job['id']/'result.json').exists() for job in registration['jobs']),registered=3,failures=failures,target_evaluation_pending=True))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--register-only',action='store_true')
    args=parser.parse_args()
    register() if args.register_only else run()
