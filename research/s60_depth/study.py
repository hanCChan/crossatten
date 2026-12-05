"""Resumable, source-only S60-B/C. Never modifies S58 or its dependencies."""
from pathlib import Path
import sys,math,time,subprocess
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'research/s58_shen_a2'))
import s58 as old
from s58 import torch,np,F,read,write,write_csv,digest,cpu_state,state_sha,atomic_torch,setup,now
from s58 import generator,Channel,stable_seed
from cm_lp_fr import build_fr
from s26_training import learning_rate
from xa.frontends import awgn
import design

EXEC=Path('D:/crossatten/.execution-s60bc')
RUNS=EXEC/'runs';PUB=HERE/'evidence';OUT=HERE/'results'
REG=PUB/'S60BC_REGISTRATION.json'


def spec(depth):return read(PUB/'S60B_DEPTH_DESIGN.json')['matched_candidates'][str(depth)]


def build(arm,seed):
    if arm=='FR':return build_fr(seed)
    model=old.build(seed)
    depth=int(arm[1:])
    if depth==4:return model
    layers=[]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(stable_seed('S60B-tokenizer',depth,seed))
        for i,l in enumerate(spec(depth)['layers']):
            layers.append(torch.nn.ConstantPad1d((l['padding_left'],l['padding_right']),0.))
            layers.append(torch.nn.Conv1d(l['in_channels'],l['out_channels'],l['kernel'],l['stride'],groups=l['groups']))
            if i<depth-1:layers.extend((torch.nn.BatchNorm1d(l['out_channels']),torch.nn.GELU()))
    model.net.embedder.cnn_stem.tokenize=torch.nn.Sequential(*layers)
    return model


def shared(model):return {k:v for k,v in cpu_state(model).items() if not k.startswith('net.embedder.cnn_stem.tokenize.')}


def jobs():
    result=[]
    for ref in old.verified_seal()['jobs']:
        for study,arm,recipe in [('B',f'H{d}','A2') for d in (2,3,5)]+[('C','H4','A'),('C','FR','A'),('C','FR','A2')]:
            m=build(arm,ref['seed']);reference=old.build(ref['seed'])
            assert all(torch.equal(v,shared(reference)[k]) for k,v in shared(m).items())
            result.append(dict(id=f'{study}_{arm}_{recipe}_f{ref["fold"]}_s{ref["seed_label"]}',study=study,
                arm=arm,recipe=recipe,fold=ref['fold'],seed_label=ref['seed_label'],seed=ref['seed'],
                parameters=sum(p.numel() for p in m.parameters()),initial_full_sha256=state_sha(m),
                epoch_limit=200,batch_unique_packets=64,updates_per_epoch=125,update_limit=25000,
                train_packets=8000,validation_packets=2000))
    assert len(result)==36
    return result


def initialize(job):
    setup(job['seed']);m=build(job['arm'],job['seed']).cuda()
    assert state_sha(m)==job['initial_full_sha256']
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0005)
    return m,opt,generator(job['seed']),generator(job['seed']+1)


def epoch(m,opt,order,noise,channel,job,ep,x,y):
    if job['recipe']=='A2':return old.frozen_a2_epoch(m,opt,order,channel,job,ep,x,y)
    m.train();total=torch.zeros((),device='cuda')
    for step,ids in enumerate(torch.randperm(len(y),device='cuda',generator=order).split(64)):
        opt.param_groups[0]['lr']=learning_rate((ep-1)*job['updates_per_epoch']+step,job['updates_per_epoch'],job['epoch_limit'])
        loss=F.cross_entropy(m(awgn(x[ids],0,50,noise)),y[ids]);assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();total+=loss.detach()*len(ids)
    return float(total/len(y))


def check():
    PUB.mkdir(parents=True,exist_ok=True);EXEC.mkdir(parents=True,exist_ok=True)
    matrix=jobs();checks=[];setup(60060)
    for arm in ('H2','H3','H4','H5','FR'):
        m=build(arm,1234).cuda().eval();tokenizer=m.net.embedder.cnn_stem.tokenize
        observed=[]
        def observe(layer,inputs,output):observed.append(int(output.numel()*layer.in_channels//layer.groups*layer.kernel_size[0]))
        hs=[l.register_forward_hook(observe) for l in tokenizer.modules() if isinstance(l,torch.nn.Conv1d)]
        x=torch.randn(2,32,8192,device='cuda',requires_grad=True);out=tokenizer(x)
        assert out.shape==(2,64,32)
        for h in hs:h.remove()
        if arm!='FR':
            expected=spec(int(arm[1:]));assert sum(observed)//2==expected['tokenizer_conv_macs']
            assert sum(p.numel() for p in m.parameters())==expected['parameters']
        value=(out[0,:,2]*torch.linspace(.1,1,64,device='cuda')).sum()
        g=torch.autograd.grad(value,x)[0][0].abs().amax(0).nonzero().flatten()
        assert len(g)>0
        raw=torch.randn(4,2,8192,device='cuda');m.train();loss=F.cross_entropy(m(raw),torch.arange(4,device='cuda'))
        loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        checks.append(dict(arm=arm,parameters=sum(p.numel() for p in m.parameters()),tokenizer_MAC=sum(observed)//2,
            token_shape=list(out.shape[1:]),gradient_support_span=int(g[-1]-g[0]+1),gradient_active_positions=len(g),finite_all_gradients=True))
        del m,x,out,raw,loss,g;torch.cuda.empty_cache()
    recoveries=[]
    for arm,recipe in [('H2','A2'),('FR','A')]:
        job=dict(next(j for j in matrix if j['arm']==arm and j['recipe']==recipe),updates_per_epoch=1,epoch_limit=7)
        m,opt,order,noise=initialize(job);x=torch.randn(64,2,8192,device='cuda');y=torch.arange(64,device='cuda')%10
        channel=Channel('cuda');epoch(m,opt,order,noise,channel,job,1,x,y)
        snapshot=dict(model=cpu_state(m),optimizer=opt.state_dict(),rng=old.old.rng_state(order),noise=noise.get_state())
        atomic_torch(EXEC/'synthetic_resume.pt',snapshot)
        loss=epoch(m,opt,order,noise,channel,job,2,x,y);expected=cpu_state(m)
        snap=torch.load(EXEC/'synthetic_resume.pt',map_location='cpu',weights_only=True)
        m.load_state_dict(snap['model']);opt.load_state_dict(snap['optimizer']);old.old.restore_rng(snap['rng'],order);noise.set_state(snap['noise'])
        assert epoch(m,opt,order,noise,channel,job,2,x,y)==loss
        assert all(torch.equal(v,cpu_state(m)[k]) for k,v in expected.items())
        recoveries.append(dict(arm=arm,recipe=recipe,full128_view_or64_input_step=True,next_epoch_exact=True))
        del m,opt,x,y,expected,snap,snapshot;torch.cuda.empty_cache()
    for job in old.verified_seal()['jobs']:
        assert state_sha(build('H4',job['seed']))==job['initial_full_sha256']
    denied=0
    for fold in (0,1):
        for rx in old.original_data.PROTOCOL['confirm_receivers']+old.original_data.PROTOCOL['blind_receivers_never_open']:
            try:old.original_data.check_role(fold,rx,'fit')
            except PermissionError:denied+=1
            else:raise AssertionError('Protected RX exposed')
    write(PUB/'S60BC_ENGINEERING.json',dict(status='PASS',models=checks,recovery=recoveries,
        reused_S58_initializations_exact=True,protected_negative_role_checks=denied,formal_fits=0))
    print('S60 B/C active MAC, shape, shared init, gradients, exact resume and protected RX checks PASS',flush=True)


def dependencies():
    paths=set(HERE.glob('*.py'))
    for mod in list(sys.modules.values()):
        filename=getattr(mod,'__file__',None)
        if filename:
            p=Path(filename).resolve()
            if p.suffix=='.py' and p.is_file() and p.is_relative_to(ROOT):paths.add(p)
    return {str(p):digest(p) for p in sorted(paths)}


def register():
    if REG.exists():return verified_plan()
    assert read(PUB/'S60BC_ENGINEERING.json')['status']=='PASS'
    old.verified_seal();matrix=jobs()
    write(REG,dict(status='FROZEN_AUTHORIZED',registered_at=now(),authority='User supplied S60 B/C execution instruction; no further approval required',
        jobs=matrix,new_fits=36,B_new_fits=18,C_new_fits=18,total_update_limit=900000,
        S58_registration_sha256=digest(old.REG),S58_seal_sha256=digest(old.SEAL),source_freeze_sha256=digest(old.original_data.FREEZE),
        engineering_sha256=digest(PUB/'S60BC_ENGINEERING.json'),design_sha256=digest(PUB/'S60B_DEPTH_DESIGN.json'),
        protocol_sha256=digest(HERE/'S60BC_PROTOCOL.zh-CN.md'),code_sha256=dependencies(),
        reused_H4_A2=[old.verify_fit(j) for j in read(old.REG)['jobs']],
        precision='FP32, both TF32 flags off',selection='earliest minimum source RX equal clean CE',
        all_new_A_rerun_for_TF32_alignment=True,protected_or_Confirm_RX_access=False,
        recipe_compute_equal=False,A_views_per_packet=1,A2_views_per_packet=2,
        B_selection=dict(mean_accuracy_tolerance_pp=.2,worst_RX_tolerance_pp=.2,final_tiebreak='B128 p50, parameters, depth')))
    write_csv(PUB/'S60BC_MATRIX.csv',matrix)


def verified_plan():
    p=read(REG);assert p['status']=='FROZEN_AUTHORIZED'
    for file,key in [(old.REG,'S58_registration_sha256'),(old.SEAL,'S58_seal_sha256'),(old.original_data.FREEZE,'source_freeze_sha256'),
        (PUB/'S60BC_ENGINEERING.json','engineering_sha256'),(PUB/'S60B_DEPTH_DESIGN.json','design_sha256'),(HERE/'S60BC_PROTOCOL.zh-CN.md','protocol_sha256')]:
        assert digest(file)==p[key],str(file)
    for file,h in p['code_sha256'].items():assert digest(file)==h,file
    return p


def verify_fit(job):
    folder=RUNS/job['id'];r=read(folder/'result.json')
    assert r['job']==job and r['status']=='COMPLETE' and r['registration_sha256']==digest(REG)
    assert r['epochs_completed']==200 and r['updates']==25000
    for name,h in r['sealed_sha256'].items():assert digest(folder/name)==h
    return r


def fit(job,arrays):
    folder=RUNS/job['id'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():return verify_fit(job)
    m,opt,order,noise=initialize(job);channel=Channel('cuda');history=[];best=None;best_ce=float('inf');best_epoch=0
    cfg=dict(job=job,registration_sha256=digest(REG),torch=str(torch.__version__),gpu=torch.cuda.get_device_name())
    resume=folder/'resume.pt'
    if resume.exists():
        snap=torch.load(resume,map_location='cpu',weights_only=True);assert snap['config']==cfg
        m.load_state_dict(snap['model']);opt.load_state_dict(snap['optimizer']);old.old.restore_rng(snap['rng'],order);noise.set_state(snap['noise'])
        history,best,best_ce,best_epoch=[snap[k] for k in ('history','best','best_ce','best_epoch')];del snap
    else:write(folder/'config.json',cfg)
    tr,va=arrays['train'],arrays['validation']
    for ep in range(len(history)+1,201):
        t=time.perf_counter();loss=epoch(m,opt,order,noise,channel,job,ep,tr['x'],tr['y'])
        scores=old.baseline.predict(m,va['x']);ce=old.baseline.rx_ce(scores,va['y'],va['rx']);assert math.isfinite(ce)
        if ce<best_ce:best,best_ce,best_epoch=cpu_state(m),ce,ep
        history.append(dict(epoch=ep,updates=125*ep,training_objective=loss,source_validation_CE=ce,
            source_accuracy_pct=100*float((scores.argmax(1)==va['y']).float().mean()),
            learning_rate=opt.param_groups[0]['lr'],elapsed_seconds=time.perf_counter()-t,finished_at=now()))
        atomic_torch(resume,dict(config=cfg,model=cpu_state(m),optimizer=opt.state_dict(),rng=old.old.rng_state(order),noise=noise.get_state(),
            history=history,best=best,best_ce=best_ce,best_epoch=best_epoch))
        write_csv(folder/'history.csv',history)
        write(EXEC/'LIVE.json',dict(time=now(),job=job['id'],epoch=ep,total_epochs=200,
            completed_fits=sum((RUNS/j['id']/'result.json').exists() for j in read(REG)['jobs']),total_fits=36))
        if ep==1 or ep%5==0:print(now(),job['id'],ep,'/200 sourceCE',round(ce,6),'best',best_epoch,flush=True)
    atomic_torch(folder/'model.pt',best)
    r=dict(status='COMPLETE',job=job,registration_sha256=digest(REG),epochs_completed=200,updates=25000,
        selected_epoch=best_epoch,source_validation_CE=best_ce,original_packet_exposures=1600000,
        network_input_views=1600000*(2 if job['recipe']=='A2' else 1),
        sealed_sha256={n:digest(folder/n) for n in ('model.pt','config.json','history.csv')})
    write(folder/'result.json',r);return verify_fit(job)


def sealpath(study):return PUB/f'S60{study}_ALL_FITS_SEAL.json'


def verified_seal(study):
    p=verified_plan()
    if not sealpath(study).exists():raise PermissionError('All study fits must be sealed before Dev access')
    seal=read(sealpath(study));assert seal['registration_sha256']==digest(REG)
    assert seal['fits']==[verify_fit(j) for j in p['jobs'] if j['study']==study]
    return p


def target(study,fold):
    verified_seal(study)
    EXEC.mkdir(parents=True,exist_ok=True)
    with (EXEC/'ACCESS.jsonl').open('a',encoding='utf-8') as f:
        import json
        f.write(json.dumps(dict(time=now(),study=study,fold=fold,role='Dev_after_all_study_seal'))+'\n')
    return old.target_data(fold)


def fit_all(study):
    plan=verified_plan();fold=None;arrays=None
    for j in [j for j in plan['jobs'] if j['study']==study]:
        if (RUNS/j['id']/'result.json').exists():verify_fit(j);continue
        if fold!=j['fold']:
            del arrays;torch.cuda.empty_cache();raw=old.source_data(j['fold'])
            arrays={r:{k:torch.from_numpy(np.ascontiguousarray(p[k])).cuda() for k in ('x','y','rx')} for r,p in raw.items()}
            del raw;fold=j['fold']
        fit(j,arrays)
    write(sealpath(study),dict(status='ALL_COMPLETE',registration_sha256=digest(REG),sealed_at=now(),
        fits=[verify_fit(j) for j in plan['jobs'] if j['study']==study]))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['check','register','fitB','fitC']);a=p.parse_args()
    if a.mode in ('check','register'):globals()[a.mode]()
    else:fit_all(a.mode[-1])
