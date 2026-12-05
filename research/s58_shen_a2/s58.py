"""Original Shen HStem + frozen S53 A2; six source-only, resumable fits."""
from pathlib import Path
import sys,json,subprocess,math
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'research/s56_shen_w0'))
import train_s56 as baseline
import data_s56 as original_data
import s56_common as old
from s56_common import torch,np,F,read,write,write_csv,digest,array_sha,cpu_state,state_sha,build,setup,now,atomic_torch,data_seed,historical_shared_sha
sys.path.insert(0,str(ROOT/'research/s51_physics'))
from train_final import train_epoch as frozen_a2_epoch
from physical import Channel,augmented_views,generator
from xa.train import stable_seed

EXEC=Path('D:/crossatten/.execution-s58')
PUB=HERE/'evidence'
OUT=HERE/'results'
RUNS=EXEC/'runs'
REG=PUB/'S58_REGISTRATION.json'
SEAL=PUB/'S58_FIT_SEAL.json'

def exclusive():
    from contextlib import contextmanager
    @contextmanager
    def acquire():
        EXEC.mkdir(parents=True,exist_ok=True)
        with (EXEC/'runner.lock').open('a+b') as f:
            if f.seek(0,2)==0:f.write(b'0');f.flush()
            f.seek(0)
            import msvcrt;msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            yield
    return acquire()

def event(**values):
    EXEC.mkdir(parents=True,exist_ok=True)
    with (EXEC/'ACCESS.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(time=now(),**values))+'\n')

def jobs():
    frozen=baseline.verified_seal();result=[]
    for parent in frozen['jobs']:
        m=build(parent['data_seed']);assert state_sha(m)==parent['initial_full_sha256']
        result.append(dict(id=f'A2_HStem_f{parent["fold"]}_s{parent["seed"]}',fold=parent['fold'],seed_label=parent['seed'],
            seed=parent['data_seed'],arm='HStem-MHA',parameters=133690,batch_unique_packets=64,
            epoch_limit=200,updates_per_epoch=125,update_limit=25000,train_packets=8000,validation_packets=2000,
            initial_full_sha256=state_sha(m),initial_shared_sha256=historical_shared_sha(m)))
    return result

def check_rx(fold,rx,role):
    if role=='target' and not SEAL.exists():raise PermissionError('S58 all-six training seal is required before Dev IQ access')
    return original_data.check_role(fold,rx,'target' if role=='target' else 'fit',seal_checked=role=='target')

def cell(fold,rx,role):
    folder=check_rx(fold,rx,role);frozen=read(original_data.FREEZE)['cells'][rx]
    for name,h in frozen['files_sha256'].items():assert digest(folder/name)==h
    r={k:np.load(folder/(k+'.npy'),mmap_mode='r',allow_pickle=False) for k in ('x','y','rows')}
    r['ids']=original_data.RX.index(rx)*2000+np.arange(2000,dtype=np.int64)
    event(role=role,fold=fold,rx=rx,packets=2000);return r

def source_data(fold):
    part=read(original_data.FREEZE)['splits'][str(fold)];assert digest(part['path'])==part['sha256']
    blocks=[cell(fold,rx,'source') for rx in part['source_rx']]
    pool={k:np.concatenate([b[k] for b in blocks]) for k in ('x','y','rows','ids')}
    pool['rx']=np.repeat(np.arange(5,dtype=np.int64),2000)
    lookup={int(v):i for i,v in enumerate(pool['ids'])}
    with np.load(part['path'],allow_pickle=False) as f:
        return {role:{k:v[[lookup[int(i)] for i in f[role]]] for k,v in pool.items()} for role in ('train','validation')}

def target_data(fold):
    blocks=[]
    for rx in original_data.PROTOCOL['folds'][fold]['dev_val']:
        d=cell(fold,rx,'target');d['rx']=np.full(2000,original_data.RX.index(rx),dtype=np.int64);blocks.append(d)
    return {k:np.concatenate([b[k] for b in blocks]) for k in ('x','y','rows','ids','rx')}

def initialize(job):
    setup(job['seed']);model=build(job['seed']).cuda()
    if 'initial_full_sha256' in job:assert state_sha(model)==job['initial_full_sha256']
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0005)
    return model,optimizer,generator(job['seed'])

def check():
    PUB.mkdir(parents=True,exist_ok=True);EXEC.mkdir(parents=True,exist_ok=True)
    planned=jobs();s53=read(ROOT/'research/s53_shen_tifs2022/evidence/S53_REGISTRATION.json')
    physics=ROOT/'research/s51_physics/physical.py'
    assert digest(physics)==s53['physics_sha256']
    for name,h in s53['dependency_sha256'].items():
        if Path(name).name in ('physical.py','train_final.py','siamese.py','s26_training.py'):assert digest(name)==h
    job=dict(planned[0],batch_unique_packets=4,updates_per_epoch=2,epoch_limit=7)
    model,opt,order=initialize(job);x=torch.randn(8,2,8192,device='cuda');y=torch.arange(8,device='cuda')%10;channel=Channel('cuda')
    streams=lambda epoch:[generator(stable_seed('S51-view',job['seed'],epoch,n)) for n in range(3)]
    views=augmented_views(x,'A2',150,channel,streams(1))
    assert views.shape==(16,2,8192) and torch.isfinite(views).all() and not torch.equal(*views.chunk(2))
    assert torch.equal(views,augmented_views(x,'A2',150,channel,streams(1)))
    frozen_a2_epoch(model,opt,order,channel,job,1,x,y)
    saved=dict(model=cpu_state(model),optimizer=opt.state_dict(),rng=old.rng_state(order))
    atomic_torch(EXEC/'synthetic_resume.pt',saved)
    loss=frozen_a2_epoch(model,opt,order,channel,job,2,x,y);expected=cpu_state(model)
    snapshot=torch.load(EXEC/'synthetic_resume.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(snapshot['model']);opt.load_state_dict(snapshot['optimizer']);old.restore_rng(snapshot['rng'],order)
    assert frozen_a2_epoch(model,opt,order,channel,job,2,x,y)==loss
    assert all(torch.equal(v,expected[k]) for k,v in cpu_state(model).items())
    # Test the real 64-original / 128-view forward on synthetic data.
    model,opt,order=initialize(planned[0]);batch_sizes=[]
    hook=model.register_forward_pre_hook(lambda module,args:batch_sizes.append(len(args[0])))
    x=torch.randn(64,2,8192,device='cuda');y=torch.arange(64,device='cuda')%10
    full=dict(planned[0],updates_per_epoch=1)
    value=frozen_a2_epoch(model,opt,order,channel,full,1,x,y);hook.remove()
    assert math.isfinite(value) and batch_sizes==[128]
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    denied=0
    for fold in (0,1):
        examples=[(original_data.PROTOCOL['folds'][fold]['dev_val'][0],'source'),
            (original_data.PROTOCOL['folds'][fold]['dev_val'][0],'target')]
        examples +=[(rx,'source') for rx in original_data.PROTOCOL['confirm_receivers']+original_data.PROTOCOL['blind_receivers_never_open']]
        for rx,role in examples:
            try:check_rx(fold,rx,role)
            except PermissionError:denied+=1
            else:raise AssertionError('Illegal RX access permitted')
    dependencies=set(HERE.glob('*.py'))
    for module in list(sys.modules.values()):
        filename=getattr(module,'__file__',None)
        if filename:
            p=Path(filename).resolve()
            if p.suffix=='.py' and p.is_relative_to(ROOT) and p.is_file():dependencies.add(p)
    write(PUB/'S58_ENGINEERING.json',dict(status='PASS_SYNTHETIC',native_model_parameters=133690,
        six_original_initializations_verified=True,frozen_A2_matches_S53=True,
        augmentation_repeat_exact=True,two_views_independently_augmented=True,actual_forward_batch=128,
        optimizer_model_RNG_next_epoch_resume_exact=True,finite_full_batch_gradients=True,negative_role_checks=denied,
        formal_fits=0,code_sha256={str(p):digest(p) for p in sorted(dependencies)}))
    print('S58 exact A2 kernel, six initializations, 128-view step, recovery and role checks PASS',flush=True)

def register():
    assert not REG.exists(),'Keep the frozen registration'
    engineering=read(PUB/'S58_ENGINEERING.json');assert engineering['status']=='PASS_SYNTHETIC'
    for name,h in engineering['code_sha256'].items():assert digest(name)==h
    matrix=jobs();assert len(matrix)==6 and sum(j['update_limit'] for j in matrix)==150000
    s53=ROOT/'research/s53_shen_tifs2022/evidence/S53_REGISTRATION.json'
    source=read(original_data.FREEZE)
    for cell_info in source['cells'].values():
        for name,h in cell_info['files_sha256'].items():assert digest(Path(cell_info['path'])/name)==h
    bindings={Path(p) for p in engineering['code_sha256']};bindings.update(HERE.glob('*.py'))
    write(REG,dict(status='FROZEN_AUTHORIZED',registered_at=now(),authority='2026-12-05 user steering: prioritize original Shen TMC2024 + original four-stage HStem + A2, AdamW200/b64; no EMA/BN recalibration',
        base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),jobs=matrix,new_fits=6,
        maximum_updates=150000,original_packet_exposures=9600000,augmented_view_exposures=19200000,
        source_freeze_sha256=digest(original_data.FREEZE),parent_S56_registration_sha256=digest(baseline.REG),
        original_A_evaluation_seal_sha256=digest(baseline.OUT/'S56_EVALUATION_SEAL.json'),
        S53_registration_sha256=digest(s53),engineering_sha256=digest(PUB/'S58_ENGINEERING.json'),
        protocol_sha256=digest(HERE/'S58_PROTOCOL.zh-CN.md'),code_sha256={str(p.resolve()):digest(p) for p in sorted(bindings)},
        recipe=dict(optimizer='AdamW',lr=.001,weight_decay=.0005,epochs=200,batch_unique=64,batch_augmented=128,
            schedule='Exact S26 zero-based update 5-epoch warmup then cosine',EMA=False,BN_recalibration=False,
            augmentation='Exact S51/S53 A2: CFO +/-150Hz, phase +/-pi, 50% ordinary AWGN0..50dB versus 50% native Channel with own10..40dB noise',
            loss='one joint128-view model forward, mean CE; no consistency term',
            selection='earliest minimum clean source RX-equal CE; no early stopping'),
        evaluation_gate='all six complete200-epoch checkpoints sealed before any S58 Dev IQ access',
        precision='FP32, both TF32 flags off; historical A training allowed cuDNN TF32, original scores retained',
        primary_reference='S56 frozen original A predictions under same FP32-off evaluation; historical97.335 retained separately',
        uncertainty=dict(unit='RX after averaging fixed3seeds; conditional on models and historicalRX',draws=10000,seed=58058),
        protected_or_Confirm_IQ_access=False,manuscript_modified=False,W0_24_fit_matrix_started=False))
    write_csv(PUB/'S58_MATRIX.csv',matrix)
    print('S58 registered six original-Shen A2 fits, 150000 updates; no W0 grid',flush=True)

def verified_plan():
    plan=read(REG);assert plan['status']=='FROZEN_AUTHORIZED' and len(plan['jobs'])==6
    baseline.verified_seal()
    assert digest(original_data.FREEZE)==plan['source_freeze_sha256'] and digest(baseline.REG)==plan['parent_S56_registration_sha256']
    assert digest(baseline.OUT/'S56_EVALUATION_SEAL.json')==plan['original_A_evaluation_seal_sha256']
    assert digest(HERE/'S58_PROTOCOL.zh-CN.md')==plan['protocol_sha256']
    assert digest(PUB/'S58_ENGINEERING.json')==plan['engineering_sha256']
    for name,h in plan['code_sha256'].items():assert digest(name)==h,name
    return plan

def verify_fit(job):
    folder=RUNS/job['id'];r=read(folder/'result.json')
    assert r['job']==job and r['registration_sha256']==digest(REG) and r['status']=='COMPLETE'
    assert r['epochs_completed']==200 and r['updates']==25000
    for name,h in r['sealed_sha256'].items():assert digest(folder/name)==h
    return r

def fit(job,arrays):
    folder=RUNS/job['id'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():return verify_fit(job)
    model,opt,order=initialize(job);channel=Channel('cuda')
    cfg=dict(job=job,registration_sha256=digest(REG),torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),numeric_mode='FP32, both TF32 flags off')
    resume=folder/'resume.pt';history=[];best=None;best_ce=float('inf');best_epoch=0
    if resume.exists():
        snapshot=torch.load(resume,map_location='cpu',weights_only=True);assert snapshot['config']==cfg
        model.load_state_dict(snapshot['model']);opt.load_state_dict(snapshot['optimizer']);old.restore_rng(snapshot['rng'],order)
        history,best,best_ce,best_epoch=[snapshot[k] for k in ('history','best','best_ce','best_epoch')];del snapshot
    else:write(folder/'config.json',cfg)
    tr,va=arrays['train'],arrays['validation']
    for epoch in range(len(history)+1,201):
        started=now();loss=frozen_a2_epoch(model,opt,order,channel,job,epoch,tr['x'],tr['y'])
        scores=baseline.predict(model,va['x']);ce=baseline.rx_ce(scores,va['y'],va['rx']);assert math.isfinite(ce)
        if ce<best_ce:best,best_ce,best_epoch=cpu_state(model),ce,epoch
        history.append(dict(epoch=epoch,update=125*epoch,training_view_CE=loss,source_RX_equal_CE=ce,
            source_accuracy_pct=100*float((scores.argmax(1)==va['y']).float().mean()),learning_rate=opt.param_groups[0]['lr'],
            started_at=started,finished_at=now()))
        atomic_torch(resume,dict(config=cfg,model=cpu_state(model),optimizer=opt.state_dict(),rng=old.rng_state(order),
            history=history,best=best,best_ce=best_ce,best_epoch=best_epoch))
        write_csv(folder/'history.csv',history)
        if epoch==1 or epoch%5==0:print(now(),job['id'],epoch,'/200 sourceCE',round(ce,6),'best',best_epoch,flush=True)
    atomic_torch(folder/'model.pt',best)
    record=dict(status='COMPLETE',job=job,registration_sha256=digest(REG),epochs_completed=200,updates=25000,
        selected_epoch=best_epoch,source_validation_RX_equal_CE=best_ce,original_packet_exposures=1600000,augmented_view_exposures=3200000,
        sealed_sha256={name:digest(folder/name) for name in ('model.pt','config.json','history.csv')})
    write(folder/'result.json',record);return verify_fit(job)

def fit_all():
    plan=verified_plan();raw=None;arrays=None;fold=None
    with exclusive():
        for job in plan['jobs']:
            if (RUNS/job['id']/'result.json').exists():verify_fit(job);continue
            if fold!=job['fold']:
                del raw,arrays;torch.cuda.empty_cache();raw=source_data(job['fold'])
                arrays={role:{k:torch.from_numpy(np.ascontiguousarray(part[k])).cuda() for k in ('x','y','rx')} for role,part in raw.items()}
                del raw;raw=None;fold=job['fold']
            fit(job,arrays)
        write(SEAL,dict(status='ALL_SIX_COMPLETE',registration_sha256=digest(REG),fits=[verify_fit(j) for j in plan['jobs']],sealed_at=now()))
        print('S58 all6 full200-epoch A2 models sealed; Dev evaluation permitted',flush=True)

def verified_seal():
    plan=verified_plan()
    if not SEAL.exists():raise PermissionError('All six S58 fits must be sealed')
    seal=read(SEAL);assert seal['status']=='ALL_SIX_COMPLETE' and seal['registration_sha256']==digest(REG)
    assert seal['fits']==[verify_fit(j) for j in plan['jobs']]
    return plan

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('check','register','fit'));a=p.parse_args()
    {'check':check,'register':register,'fit':fit_all}[a.mode]()
