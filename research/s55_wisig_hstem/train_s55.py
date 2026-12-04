"""Frozen 72-stage W0 study, with strict fold roles and full-epoch recovery."""
from baseline_s55 import *
from data_s55 import FREEZE,source_data
import numpy as np
import math
from ema_kernels import make_ema,calibrated_ema_candidate

REG=PUB/'S55_REGISTRATION.json'
SEAL=PUB/'S55_FIT_SEAL.json'

def register():
    data=read(FREEZE);check=read(PUB/'S55_ENGINEERING.json')
    assert data['status']=='DATA_VERIFIED' and check['status']=='PASS_SYNTHETIC'
    entry=read(PUB/'S55_ENTRY_CHECK.json');assert entry['status']=='PASS_SYNTHETIC'
    for name,expected in entry['code_sha256'].items():
        if digest(HERE/name)!=expected:raise ValueError('Training-entry checked code changed')
    for path,expected in check['code_sha256'].items():
        if digest(path)!=expected:raise ValueError('Engineering-tested source changed')
    jobs=[]
    for dataset in ('ManyRx','ManySig'):
        for fold in range(4):
            for seed in SEEDS:
                split=data['splits'][f'{dataset}_f{fold}_s{seed}']
                for method in METHODS:
                    m=build(dataset,method,seed)
                    jobs.append(dict(id=f'{dataset}__{method}__f{fold}__s{seed}',dataset=dataset,fold=fold,seed=seed,method=method,
                        epochs=40,batch=128,optimizer='Adam',learning_rate=.001,weight_decay=.001,
                        schedule='ReduceLROnPlateau(source RX-equal CE), factor0.1 patience5 minlr1e-6',
                        training='W0, historical ERM+EMA0.999, fit-only BN calibration, clean w0, no augmentation or auxiliary pretraining',
                        selection='minimum source-validation RX-equal CE; earliest exact tie',
                        parameters=sum(p.numel() for p in m.parameters()),shared_initial_sha256=shared_hash(m),
                        train_packets=split['train_packets'],validation_packets=split['validation_packets'],
                        updates_per_epoch=math.ceil(split['train_packets']/128),update_limit=40*math.ceil(split['train_packets']/128)))
    paths={Path(path) for path in check['code_sha256']}
    paths.update(HERE.glob('*.py'))
    bindings={str(p.resolve()):digest(p) for p in sorted(paths)}
    plan=dict(status='FROZEN_AUTHORIZED',registered_at=now(),
        author_authority='S54-S55 attachment, confirmed experiment expansion with WiSig priority, then continued execution',
        base_commit='5da6c193accc63092e745d4c8396003b6c797bf8',jobs=jobs,formal_stages=72,
        data_freeze_sha256=digest(FREEZE),engineering_sha256=digest(PUB/'S55_ENGINEERING.json'),entry_check_sha256=digest(PUB/'S55_ENTRY_CHECK.json'),code_sha256=bindings,
        protocol_sha256=digest(HERE/'S55_PROTOCOL.zh-CN.md'),maximum_optimizer_updates=sum(j['update_limit'] for j in jobs),
        policy='W0 historical C/W4/W5 ERM+EMA0.999,40 epochs; S31 rejected CFO not retried; A1 auxiliary pretraining not transferred',
        evaluation_gate='all 72 selected checkpoints sealed before CR/CRD model prediction',numeric_mode='FP32, matmul/cuDNN TF32 off in all phases',
        source_days=[1,2],CR_days=[1,2],CRD_days=[3,4],seeds=list(SEEDS),methods=list(METHODS),
        uncertainty='paired RX cluster bootstrap, 10000 draws, seed55501; conditional on fixed models and historical RX',
        protected_shen_iq_access=False)
    if REG.exists():raise FileExistsError('Scientific registration already exists; use resume entry')
    write(REG,plan)
    write_csv(PUB/'S55_MATRIX.csv',[{k:j[k] for k in ('id','dataset','fold','seed','method','parameters','train_packets','validation_packets','update_limit')} for j in jobs])
    print('S55 registered',len(jobs),'stages;',plan['maximum_optimizer_updates'],'maximum updates',flush=True)

def verified_plan():
    p=read(REG)
    if p['status']!='FROZEN_AUTHORIZED' or len(p['jobs'])!=72:raise PermissionError('Unregistered training')
    for path,expected in p['code_sha256'].items():
        if digest(path)!=expected:raise ValueError('Frozen code changed: '+path)
    if digest(FREEZE)!=p['data_freeze_sha256'] or digest(PUB/'S55_ENGINEERING.json')!=p['engineering_sha256']:
        raise ValueError('Data or engineering freeze changed')
    if digest(HERE/'S55_PROTOCOL.zh-CN.md')!=p['protocol_sha256']:raise ValueError('Scientific protocol changed')
    return p

@torch.inference_mode()
def predict(model,x):
    model.eval();return torch.cat([model(b) for b in x.split(256)])

def rx_ce(logits,y,rx):
    loss=F.cross_entropy(logits,y,reduction='none')
    return float(torch.stack([loss[rx==r].mean() for r in rx.unique()]).mean())

def initialize(job):
    setup(job['seed']);m=build(job['dataset'],job['method'],job['seed']).cuda()
    assert shared_hash(m)==job['shared_initial_sha256'] and sum(p.numel() for p in m.parameters())==job['parameters']
    optimizer=torch.optim.Adam(m.parameters(),lr=.001,weight_decay=.001)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=.1,patience=5,min_lr=1e-6)
    order=torch.Generator(device='cuda').manual_seed(job['seed']+10000*job['fold']+(0 if job['dataset']=='ManyRx' else 100000))
    return m,optimizer,scheduler,order,make_ema(m)

def step_epoch(model,optimizer,order,x,y,shadow=None):
    model.train();total=torch.zeros((),device='cuda')
    for ids in torch.randperm(len(y),generator=order,device='cuda').split(128):
        loss=F.cross_entropy(model(x[ids]),y[ids]);assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        if shadow is not None:shadow.update_parameters(model)
        total+=loss.detach()*len(ids)
    return float(total/len(y))

def verify_fit(job):
    folder=RUNS/job['id'];r=read(folder/'result.json')
    if r['job']!=job or r['registration_sha256']!=digest(REG) or r['status']!='COMPLETE':raise ValueError('Fit binding differs')
    for name,expected in r['sealed_sha256'].items():
        if digest(folder/name)!=expected:raise ValueError('Sealed fit bytes changed')
    assert r['epochs_completed']==40 and r['updates']==job['update_limit']
    return r

def fit(job,data):
    folder=RUNS/job['id']
    if (folder/'result.json').exists():return verify_fit(job)
    folder.mkdir(parents=True,exist_ok=True)
    model,opt,scheduler,order,shadow=initialize(job)
    config=dict(job=job,registration_sha256=digest(REG),torch=str(torch.__version__),gpu=torch.cuda.get_device_name())
    resume=folder/'resume.pt'
    history=[];best=None;best_ce=float('inf');best_epoch=0
    if resume.exists():
        saved=torch.load(resume,weights_only=True,map_location='cpu');assert saved['config']==config
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
        shadow.load_state_dict(saved['shadow'])
        restore_rng(saved['rng'],order)
        history,best,best_ce,best_epoch=[saved[k] for k in ('history','best','best_ce','best_epoch')]
        del saved
    else:write(folder/'config.json',config)
    tr,va=data['train'],data['validation']
    for epoch in range(len(history)+1,41):
        loss=step_epoch(model,opt,order,tr['features'],tr['y'],shadow)
        raw_ce=rx_ce(predict(model,va['features']),va['y'],va['rx'])
        candidate,cal=calibrated_ema_candidate(shadow,tr['features'].split(128),role='fit_train')
        assert cal['samples']==job['train_packets']
        scores=predict(candidate,va['features']);ce=rx_ce(scores,va['y'],va['rx']);assert math.isfinite(ce)
        if ce<best_ce:best,best_ce,best_epoch=cpu_state(candidate),ce,epoch
        history.append(dict(epoch=epoch,training_ce=loss,source_rx_equal_ce=ce,
            raw_source_rx_equal_ce=raw_ce,BN_calibration_samples=cal['samples'],
            source_packet_accuracy_pct=100*float((scores.argmax(1)==va['y']).float().mean()),learning_rate=opt.param_groups[0]['lr']))
        scheduler.step(raw_ce)
        atomic_torch(resume,dict(config=config,model=cpu_state(model),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
            shadow=cpu_state(shadow),rng=rng_state(order),history=history,best=best,best_ce=best_ce,best_epoch=best_epoch))
        if epoch==1 or epoch%10==0:print(job['id'],epoch,'source CE',round(ce,6),'best',best_epoch,flush=True)
    atomic_torch(folder/'model.pt',best);write_csv(folder/'history.csv',history)
    record=dict(status='COMPLETE',job=job,registration_sha256=digest(REG),epochs_completed=40,updates=job['update_limit'],
        selected_epoch=best_epoch,source_validation_rx_equal_ce=best_ce,
        sealed_sha256={name:digest(folder/name) for name in ('model.pt','config.json','history.csv')})
    write(folder/'result.json',record);return verify_fit(job)

def load_source(job):
    raw=source_data(job['dataset'],job['fold'],job['seed']);out={}
    with torch.no_grad():
        for role,part in raw.items():
            out[role]={k:torch.from_numpy(part[k]).cuda() for k in ('y','rx')}
            out[role]['features']=torch.cat([features(torch.from_numpy(x).cuda()) for x in np.array_split(part['x'],math.ceil(len(part['x'])/512))])
    return out

def fit_all():
    plan=verified_plan();cache=None;key=None
    with exclusive():
        for job in plan['jobs']:
            if (RUNS/job['id']/'result.json').exists():verify_fit(job);continue
            nextkey=job['dataset'],job['fold'],job['seed']
            if nextkey!=key:
                del cache;torch.cuda.empty_cache();cache=load_source(job);key=nextkey
            fit(job,cache)
        fits=[verify_fit(j) for j in plan['jobs']]
        write(SEAL,dict(registration_sha256=digest(REG),fits=fits));print('S55 all72 checkpoints sealed',flush=True)

def verified_seal():
    plan=verified_plan()
    if not SEAL.exists():raise PermissionError('All72 checkpoints must be sealed before target prediction')
    assert read(SEAL)==dict(registration_sha256=digest(REG),fits=[verify_fit(j) for j in plan['jobs']])
    return plan

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('register','fit'));a=p.parse_args()
    register() if a.mode=='register' else fit_all()
