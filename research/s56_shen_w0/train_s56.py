"""Six preregistered W0 recipe-transfer fits on the unchanged Shen HStem."""
from s56_common import *
from data_s56 import FREEZE,source_data,PROTOCOL
import math,subprocess

REG=PUB/'S56_REGISTRATION.json'
SEAL=PUB/'S56_FIT_SEAL.json'

def rx_ce(logits,y,rx):
    loss=F.cross_entropy(logits,y,reduction='none')
    return float(torch.stack([loss[rx==r].mean() for r in rx.unique()]).mean())

@torch.inference_mode()
def predict(model,x):
    model.eval();return torch.cat([model(b) for b in x.split(128)])

def initialize(job):
    seed=job['data_seed'];setup(seed);model=build(seed).cuda()
    if 'initial_full_sha256' in job:assert state_sha(model)==job['initial_full_sha256']
    opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.001)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.1,patience=5,min_lr=1e-6)
    order=torch.Generator(device='cuda').manual_seed(seed)
    return model,opt,scheduler,order,make_ema(model)

def step_epoch(model,opt,order,x,y,shadow,batch=128):
    model.train();total=torch.zeros((),device='cuda')
    for ids in torch.randperm(len(y),generator=order,device='cuda').split(batch):
        logits=model(x[ids]);loss=F.cross_entropy(logits,y[ids]);assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();shadow.update_parameters(model)
        total+=loss.detach()*len(ids)
    return float(total/len(y))

def register():
    if REG.exists():raise FileExistsError('Existing registration is immutable')
    data=read(FREEZE);check=read(PUB/'S56_ENTRY_CHECK.json');assert check['status']=='PASS_SYNTHETIC'
    for path,h in check['code_sha256'].items():assert digest(path)==h
    jobs=[]
    for fold in (0,1):
        for seed in SEEDS:
            m=build(data_seed(fold,seed));ref=next(r for r in data['references'] if (r['fold'],r['seed'])==(fold,seed))
            assert historical_shared_sha(m)==read(Path(ref['checkpoint']).parent/'config.json')['initial_shared_sha256']
            jobs.append(dict(id=f'W0_HStem_f{fold}_s{seed}',fold=fold,seed=seed,data_seed=data_seed(fold,seed),parameters=133690,
                epochs=40,batch=128,train_packets=8000,validation_packets=2000,updates_per_epoch=63,update_limit=2520,
                initial_full_sha256=state_sha(m),initial_shared_sha256=historical_shared_sha(m)))
    paths={Path(p) for p in check['code_sha256']};paths.update(HERE.glob('*.py'))
    write(REG,dict(status='FROZEN_AUTHORIZED',registered_at=now(),author_authority='2026-12-05 user instruction to execute the attached six-fit original-Shen W0 transfer plan',
        attachment_path='C:/Users/HanChengcheng/.codex/attachments/cf091268-11c6-44ef-b2fa-83f226985239/已粘贴的文本.txt',
        base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),jobs=jobs,new_fits=6,
        maximum_updates=15120,source_data_sha256=digest(FREEZE),entry_check_sha256=digest(PUB/'S56_ENTRY_CHECK.json'),
        protocol_sha256=digest(HERE/'S56_PROTOCOL.zh-CN.md'),code_sha256={str(p.resolve()):digest(p) for p in sorted(paths)},
        recipe=dict(optimizer='Adam',lr=.001,weight_decay=.001,batch=128,epochs=40,early_stop=False,
            schedule='Plateau on raw clean source RX-equal CE;factor0.1,patience5,minlr1e-6',
            ema=.999,bn='update_bn deployment copy using fit_train only each epoch',augmentation='none',
            selection='earliest minimum calibrated EMA clean source RX-equal CE'),
        comparison='Whole-recipe transfer; A 200ep/b64/25000 updates versus B40ep/b128/2520updates, not equal training budget',
        numeric_mode='B training and both A/B unified evaluation FP32, matmul/cuDNN TF32 off; historical A training cuDNN TF32 allowed',
        target_gate='all six B weights/configs/histories sealed before any current Dev prediction',
        confirm_access=False,protected_access=False,additional_C_or_ablation_fits=False))
    write_csv(PUB/'S56_MATRIX.csv',jobs)
    print('S56 registered six W0 fits, 15120 updates; existing A is preserved',flush=True)

def verified_plan():
    plan=read(REG);assert plan['status']=='FROZEN_AUTHORIZED' and len(plan['jobs'])==6
    for name,h in plan['code_sha256'].items():
        if digest(name)!=h:raise ValueError('Frozen code changed '+name)
    assert digest(FREEZE)==plan['source_data_sha256'] and digest(PUB/'S56_ENTRY_CHECK.json')==plan['entry_check_sha256']
    assert digest(HERE/'S56_PROTOCOL.zh-CN.md')==plan['protocol_sha256']
    frozen=read(FREEZE)
    assert digest(ROOT/'configs/protocol.json')==frozen['protocol_sha256']
    assert digest(PUB/'S56_PACKET_LEDGER.csv')==frozen['packet_ledger_sha256']
    assert digest(frozen['historical_A_result_path'])==frozen['historical_A_result_sha256']
    for reference in frozen['references']:
        p=Path(reference['checkpoint']);assert digest(p)==reference['checkpoint_sha256']
        for name,key in (('config.json','config_sha256'),('metrics.json','metrics_sha256'),('history.csv','history_sha256')):
            assert digest(p.parent/name)==reference[key]
    return plan

def verify_fit(job):
    p=RUNS/job['id'];r=read(p/'result.json')
    assert r['status']=='COMPLETE' and r['job']==job and r['registration_sha256']==digest(REG)
    assert r['epochs_completed']==40 and r['updates']==2520
    for name,h in r['sealed_sha256'].items():assert digest(p/name)==h
    return r

def fit(job,data):
    folder=RUNS/job['id'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():return verify_fit(job)
    model,opt,scheduler,order,shadow=initialize(job)
    config=dict(job=job,registration_sha256=digest(REG),torch=str(torch.__version__),gpu=torch.cuda.get_device_name())
    resume=folder/'resume.pt';history=[];best=None;best_ce=float('inf');best_epoch=0
    if resume.exists():
        saved=torch.load(resume,weights_only=True,map_location='cpu');assert saved['config']==config
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
        shadow.load_state_dict(saved['shadow']);restore_rng(saved['rng'],order)
        history,best,best_ce,best_epoch=[saved[k] for k in ('history','best','best_ce','best_epoch')];del saved
    else:write(folder/'config.json',config)
    tr,va=data['train'],data['validation']
    for epoch in range(len(history)+1,41):
        start=now();loss=step_epoch(model,opt,order,tr['x'],tr['y'],shadow)
        raw_ce=rx_ce(predict(model,va['x']),va['y'],va['rx'])
        candidate,cal=calibrated_ema_candidate(shadow,tr['x'].split(128),role='fit_train');assert cal['samples']==8000
        scores=predict(candidate,va['x']);ce=rx_ce(scores,va['y'],va['rx']);assert math.isfinite(ce)
        if ce<best_ce:best,best_ce,best_epoch=cpu_state(candidate),ce,epoch
        history.append(dict(epoch=epoch,training_ce=loss,source_rx_equal_ce=ce,raw_source_rx_equal_ce=raw_ce,
            source_packet_accuracy_pct=100*float((scores.argmax(1)==va['y']).float().mean()),
            BN_calibration_samples=8000,learning_rate=opt.param_groups[0]['lr'],started_at=start,finished_at=now()))
        scheduler.step(raw_ce)
        atomic_torch(resume,dict(config=config,model=cpu_state(model),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
            shadow=cpu_state(shadow),rng=rng_state(order),history=history,best=best,best_ce=best_ce,best_epoch=best_epoch))
        write_csv(folder/'history.csv',history)
        print(now(),job['id'],epoch,'/40 sourceCE',round(ce,6),'best',best_epoch,flush=True)
        del candidate,scores
    atomic_torch(folder/'model.pt',best)
    result=dict(status='COMPLETE',job=job,registration_sha256=digest(REG),epochs_completed=40,updates=2520,
        selected_epoch=best_epoch,source_validation_rx_equal_ce=best_ce,
        sealed_sha256={n:digest(folder/n) for n in ('model.pt','config.json','history.csv')})
    write(folder/'result.json',result);return verify_fit(job)

def fit_all():
    plan=verified_plan();key=None;data=None
    with exclusive():
        for job in plan['jobs']:
            if (RUNS/job['id']/'result.json').exists():verify_fit(job);continue
            if key!=job['fold']:
                del data;torch.cuda.empty_cache()
                raw=source_data(job['fold'])
                data={role:{k:torch.from_numpy(np.ascontiguousarray(part[k])).cuda() for k in ('x','y','rx')} for role,part in raw.items()}
                del raw;key=job['fold']
            fit(job,data)
        write(SEAL,dict(status='ALL_SIX_COMPLETE',registration_sha256=digest(REG),fits=[verify_fit(j) for j in plan['jobs']],sealed_at=now()))
        print('S56 all6 W0 weights sealed; unified A/B Dev evaluation permitted',flush=True)

def verified_seal():
    plan=verified_plan()
    if not SEAL.exists():raise PermissionError('All six B fits must be sealed')
    seal=read(SEAL);assert seal['status']=='ALL_SIX_COMPLETE' and seal['registration_sha256']==digest(REG)
    assert seal['fits']==[verify_fit(j) for j in plan['jobs']]
    return plan

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('register','fit'));a=p.parse_args()
    register() if a.mode=='register' else fit_all()
