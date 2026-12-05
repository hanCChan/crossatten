"""Source-only SingleRX Ma/FAN/IB-RFF extension; separate from frozen S59."""
from pathlib import Path
import os,sys,math,json,csv,time,subprocess,hashlib
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'research/s59_cross_hardware'))
import s59 as parent
from s59 import torch,np,F,setup,now,read,write,write_csv,digest,array_sha,cpu_state,state_sha,atomic_torch,rng_state,restore_rng,stable_seed
sys.path.insert(0,str(ROOT/'research/s53_shen_tifs2022'))
import baseline_models as external_models
from siamese import SpecSiamese,spectrum,pair_loss,Channel
import h5py

EXEC=Path('D:/crossatten/.execution-s60a')
PUB=HERE/'evidence'
OUT=HERE/'results'
RUNS=EXEC/'runs'
REG=PUB/'S60A_REGISTRATION.json'
AUTH=PUB/'S60A_AUTHORIZATION.json'
SEAL=PUB/'S60A_ALL_FITS_SEAL.json'
ARMS=('Ma-SingleRX','FAN','IB-RFF')
DIRS=parent.DIRECTIONS
SEEDS=(201,202,203)


class Model(torch.nn.Module):
    def __init__(self,arm,seed):
        super().__init__();self.arm=arm
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.net=SpecSiamese() if arm==ARMS[0] else external_models.build('FAN-stage1',seed)
    def outputs(self,x):
        if self.arm==ARMS[0]:
            return self.net(spectrum(torch.complex(x[:,0],x[:,1])))
        hidden,logits=self.net(external_models.normalize(x))
        return logits,hidden
    def forward(self,x):return self.outputs(x)[0]


def event(**kw):
    EXEC.mkdir(parents=True,exist_ok=True)
    with (EXEC/'ACCESS.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(time=now(),**kw))+'\n')


def source(direction):
    rx=DIRS[direction][0];freeze=read(parent.FREEZE);result={}
    assert digest(parent.FREEZE)==read(parent.REG)['data_freeze_sha256']
    for role,item in freeze['arrays'][rx].items():
        values={}
        for key,file in item['arrays'].items():
            path=Path(file['path']).resolve()
            assert path==parent.EXEC/'source'/rx/role/(key+'.npy') and digest(path)==file['sha256']
            values[key]=torch.from_numpy(np.load(path,allow_pickle=False)).cuda()
        result[role]=values
        event(role='source',direction=direction,rx=rx,split=role,packets=item['packets'])
    return result


def target(direction):
    verified_seal()
    rx=DIRS[direction][1];file=parent.FILES[rx]
    selected=sorted([r for r in parent.audit_rows() if r['file']==file and r['proposed_global_role']=='held_out_test'],key=lambda r:int(r['hdf_row']))
    ids=np.asarray([int(r['hdf_row']) for r in selected],dtype=np.int64)
    assert len(ids)==3000 and digest(parent.RAW/file)==read(parent.FREEZE)['raw_file_sha256'][file]
    with h5py.File(parent.RAW/file,'r') as f:x=np.asarray(f['data'][ids],dtype=np.float32).reshape(3000,2,8192)
    for v,r in zip(x,selected,strict=True):assert array_sha(v)==r['iq_float32_sha256']
    event(role='target_after_all18_seal',direction=direction,packets=3000,seal_sha256=digest(SEAL))
    return dict(x=torch.from_numpy(x).cuda(),y=np.asarray([int(r['class_index']) for r in selected]),rows=ids,
        raw_labels=np.asarray([int(r['raw_label']) for r in selected]))


def generator(seed):return torch.Generator(device='cuda').manual_seed(seed)


def jobs():
    previous=read(parent.REG)['jobs'];result=[]
    decision=read(PUB/'S60A_SOURCE_DECISION.json') if (PUB/'S60A_SOURCE_DECISION.json').exists() else None
    for direction in DIRS:
        for label in SEEDS:
            seed=next(j['seed'] for j in previous if j['direction']==direction and j['seed_label']==label)
            for arm in ARMS:
                model=Model(arm,seed)
                batch,epochs=(32,160) if arm==ARMS[0] else (128,200)
                result.append(dict(id=f'{direction}__{arm}__s{label}',direction=direction,source_rx=DIRS[direction][0],target_rx=DIRS[direction][1],
                    arm=arm,seed=seed,seed_label=label,parameters=sum(p.numel() for p in model.parameters()),
                    initial_full_sha256=state_sha(model),batch=batch,epoch_limit=epochs,updates_per_epoch=math.ceil(1600/batch),
                    update_limit=epochs*math.ceil(1600/batch),lr=.0003 if arm==ARMS[0] else .001,
                    optimizer='Adam',weight_decay=0.,early_stop_patience=30 if arm==ARMS[0] else 10,
                    lr_factor=.5 if arm==ARMS[0] else .1,lr_patience=9 if arm==ARMS[0] else 5,
                    train_packets=1600,validation_packets=400,target_packets=3000,
                    hsic_alpha=.004 if arm==ARMS[-1] else 0.,hsic_sigma=5.,
                    initialization='matching sealed FAN best-source checkpoint' if arm==ARMS[-1] else 'from scratch'))
                if decision is not None:
                    selected=decision['selected'][ARMS[1] if arm==ARMS[-1] else arm]
                    result[-1].update(lr=selected['lr'],scheduler_warmup_epochs=selected['scheduler_warmup_epochs'],
                        minimum_epochs_before_early_stop=selected['minimum_epochs_before_early_stop'])
    assert len(result)==18 and sum(j['update_limit'] for j in result)==79200
    return result


def initialize(job):
    setup(job['seed']);model=Model(job['arm'],job['seed']).cuda()
    assert state_sha(model)==job['initial_full_sha256']
    opt=torch.optim.Adam(model.parameters(),lr=job['lr'],weight_decay=0.)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=job['lr_factor'],patience=job['lr_patience'],threshold=0.,min_lr=1e-6)
    return model,opt,scheduler,generator(job['seed']),generator((job['seed']+1)%2**32)


def pools(y):
    table=torch.stack([torch.where(y==k)[0] for k in range(10)])
    assert table.shape==(10,160)
    rank=torch.empty_like(y)
    for k in range(10):rank[table[k]]=torch.arange(160,device=y.device)
    return table,rank


def objective(model,job,x,y,ids,noise,channel,table,rank):
    if job['arm']==ARMS[0]:
        offset=torch.randint(1,160,(len(ids),),device='cuda',generator=noise)
        mates=table[y[ids],(rank[ids]+offset)%160]
        assert (mates!=ids).all() and torch.equal(y[mates],y[ids])
        raw=torch.cat((x[ids],x[mates]))
        views=channel(torch.complex(raw[:,0],raw[:,1]),noise)
        logits,z=model.net(spectrum(views))
        return pair_loss(logits,z,y[ids].repeat(2)),mates
    logits,hidden=model.outputs(x[ids]);loss=F.cross_entropy(logits,y[ids])
    if job['arm']==ARMS[-1]:
        penalty=external_models.s24.hsic(hidden,external_models.normalize(x[ids]))
        loss=loss+.004*penalty.to(loss.device)
    return loss,None


def epoch(model,opt,order,noise,channel,job,x,y):
    model.train();total=torch.zeros((),device='cuda');table,rank=pools(y)
    for ids in torch.randperm(len(y),device='cuda',generator=order).split(job['batch']):
        loss,_=objective(model,job,x,y,ids,noise,channel,table,rank)
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();total+=loss.detach()*len(ids)
    return float(total/len(y))


@torch.inference_mode()
def predict(model,x):
    model.eval();return torch.cat([model(v) for v in x.split(128)])


def check():
    PUB.mkdir(parents=True,exist_ok=True);matrix=jobs();channel=Channel('cuda');checks={}
    arrays=source(next(iter(DIRS)));x,y=arrays['train']['x'],arrays['train']['y'];table,rank=pools(y)
    ids=torch.stack([table[k,0] for k in range(10)]).repeat(3)[:30]
    for arm in ARMS:
        job=next(j for j in matrix if j['arm']==arm);m,opt,scheduler,order,noise=initialize(job)
        loss,mates=objective(m,job,x,y,ids,noise,channel,table,rank);loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        checks[arm]={'parameters':job['parameters'],'loss':float(loss),'finite_gradients':True}
        if mates is not None:checks[arm]['all_positive_pairs_different_packets_same_source_TX']=True
        del m,opt,scheduler,order,noise,loss;torch.cuda.empty_cache()
    job=next(j for j in matrix if j['arm']==ARMS[0]);m,opt,sched,order,noise=initialize(job)
    # Exact next-step recovery, including separate pair/channel random stream.
    first=torch.randperm(len(y),device='cuda',generator=order)[:32]
    loss,_=objective(m,job,x,y,first,noise,channel,table,rank);opt.zero_grad();loss.backward();opt.step()
    atomic_torch(EXEC/'entry_resume.pt',dict(model=cpu_state(m),optimizer=opt.state_dict(),rng=rng_state(order),noise=noise.get_state()))
    def one_step():
        batch=torch.randperm(len(y),device='cuda',generator=order)[:32]
        loss,_=objective(m,job,x,y,batch,noise,channel,table,rank);opt.zero_grad();loss.backward();opt.step()
        return float(loss),cpu_state(m)
    value,expected=one_step();snapshot=torch.load(EXEC/'entry_resume.pt',map_location='cpu',weights_only=True)
    m.load_state_dict(snapshot['model']);opt.load_state_dict(snapshot['optimizer']);restore_rng(snapshot['rng'],order);noise.set_state(snapshot['noise'])
    value2,actual=one_step();assert value==value2 and all(torch.equal(v,actual[k]) for k,v in expected.items())
    del m,opt,sched,order,noise,loss,expected,actual,snapshot,arrays,x,y,table,rank;torch.cuda.empty_cache()
    learning=[]
    for direction in DIRS:
        arrays=source(direction);x,y=arrays['train']['x'],arrays['train']['y'];vx,vy=arrays['validation']['x'],arrays['validation']['y']
        for arm in ARMS[:2]:
            job=next(j for j in matrix if j['direction']==direction and j['arm']==arm and j['seed_label']==201)
            m,opt,sched,order,noise=initialize(job);before=float(F.cross_entropy(predict(m,vx),vy));history=[]
            for ep in range(1,11):
                loss=epoch(m,opt,order,noise,channel,job,x,y);logits=predict(m,vx);ce=float(F.cross_entropy(logits,vy))
                history.append(dict(epoch=ep,training_objective=loss,source_CE=ce,source_accuracy_pct=100*float((logits.argmax(1)==vy).float().mean()),
                    source_largest_predicted_class_fraction=float(torch.bincount(logits.argmax(1),minlength=10).max()/len(vy))))
                sched.step(ce)
                print(now(),'SOURCE CHECK',direction,arm,ep,round(ce,6),flush=True)
            write_csv(PUB/f'S60A_SOURCE_CHECK_{direction}_{arm}.csv',history)
            learning.append(dict(direction=direction,arm=arm,initial_source_CE=before,last_source_CE=ce,
                minimum_source_CE=min(r['source_CE'] for r in history),source_check_epochs=10,
                last_source_accuracy_pct=history[-1]['source_accuracy_pct'],last_largest_class_fraction=history[-1]['source_largest_predicted_class_fraction']))
            del m,opt,sched,order,noise,logits;torch.cuda.empty_cache()
        del arrays,x,y,vx,vy;torch.cuda.empty_cache()
    denied=0
    for d in DIRS:
        try:target(d)
        except (PermissionError,FileNotFoundError):denied+=1
        else:raise AssertionError('S60-A target gate failed')
    write(PUB/'S60A_ENGINEERING.json',dict(status='PASS',checks=checks,source_learning=learning,
        exact_optimizer_model_pair_channel_RNG_resume=True,negative_target_checks=denied,
        source_diagnostic_updates=1260,diagnostic_weights_discarded=True,
        formal_stages_started=0,source_check_not_full_convergence_proof=True))


def dependencies():
    paths=set(HERE.glob('*.py'))
    for module in list(sys.modules.values()):
        p=getattr(module,'__file__',None)
        if p:
            p=Path(p).resolve()
            if p.suffix=='.py' and p.is_file() and p.is_relative_to(ROOT):paths.add(p)
    manifest=read(ROOT/'24-lora-external-audit/UPSTREAM.json')
    for repo in manifest['repos']:
        if repo['repo']!='BeechburgPieStar/IB-RFF':continue
        for item in repo['files']:
            path=ROOT/'24-lora-external-audit/_upstream'/repo['repo']/item['path']
            assert digest(path)==item['sha256'];paths.add(path)
    return {str(p.resolve()):digest(p) for p in sorted(paths)}


def register():
    if REG.exists():return verified_plan()
    assert read(PUB/'S60A_ENGINEERING.json')['status']=='PASS'
    assert read(PUB/'S60A_SOURCE_DECISION.json')['status']=='PASS','Resolve source-only convergence before formal registration'
    recovery=read(PUB/'S60A_ADDITIONAL_RECOVERY.json')
    assert recovery['status']=='PASS' and recovery['code_sha256']==digest(HERE/'external.py')
    plan=dict(status='FROZEN_AUTHORIZED',registered_at=now(),authority='2026-12-05 user S60 attachment: execute18 Ma/FAN/IB stages without additional approval after source/interface checks',
        base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),jobs=jobs(),
        maximum_stages=18,from_scratch_initializations=12,maximum_updates=79200,
        parent_S59_registration_sha256=digest(parent.REG),parent_data_freeze_sha256=digest(parent.FREEZE),
        protocol_sha256=digest(HERE/'S60A_PROTOCOL.zh-CN.md'),engineering_sha256=digest(PUB/'S60A_ENGINEERING.json'),
        source_decision_sha256=digest(PUB/'S60A_SOURCE_DECISION.json'),source_grid_sha256=digest(PUB/'S60A_SOURCE_GRID.json'),
        additional_recovery_sha256=digest(PUB/'S60A_ADDITIONAL_RECOVERY.json'),
        code_sha256=dependencies(),selection='earliest minimum clean source TX-equal CE; native source-only scheduler/early-stop',
        no_target_training_or_BN=True,already_exposed_target_protocol=True,protected_Shen_RX_access=False,
        Ma_positive='different source packets, sameTX and same sourceRX, independent native Channel; adaptation, not multireceiver replication',
        FAN_LoRa_adapter='official FAN, length8192, patch512/stride256, embed128, DSCNN, SAF/FAF, dropout0.5',
        IB_policy='matching FAN selected source weight; fixed prior LoRa alpha0.004, native sigma5 HSIC; no target-driven alpha search',
        precision='FP32, both TF32 flags off',formal_source_quality_report_required=True)
    write(REG,plan);write(AUTH,dict(author_confirmed=True,authorized_at=now(),registration_sha256=digest(REG),authority=plan['authority']))
    write_csv(PUB/'S60A_MATRIX.csv',plan['jobs'])


def verified_plan():
    if not REG.exists():raise PermissionError('S60-A registration required')
    p=read(REG);a=read(AUTH)
    assert p['status']=='FROZEN_AUTHORIZED' and a['author_confirmed'] and a['registration_sha256']==digest(REG)
    assert p['parent_data_freeze_sha256']==digest(parent.FREEZE) and p['parent_S59_registration_sha256']==digest(parent.REG)
    assert digest(PUB/'S60A_ENGINEERING.json')==p['engineering_sha256'] and digest(HERE/'S60A_PROTOCOL.zh-CN.md')==p['protocol_sha256']
    assert digest(PUB/'S60A_SOURCE_DECISION.json')==p['source_decision_sha256'] and digest(PUB/'S60A_SOURCE_GRID.json')==p['source_grid_sha256']
    assert digest(PUB/'S60A_ADDITIONAL_RECOVERY.json')==p['additional_recovery_sha256']
    for file,h in p['code_sha256'].items():assert digest(file)==h,file
    return p


def verify_fit(job):
    folder=RUNS/job['id'];r=read(folder/'result.json')
    assert r['status']=='COMPLETE' and r['job']==job and r['registration_sha256']==digest(REG)
    assert 0<r['selected_epoch']<=r['epochs_completed']<=job['epoch_limit']
    assert r['updates']==r['epochs_completed']*job['updates_per_epoch']
    for name,h in r['sealed_sha256'].items():assert digest(folder/name)==h
    return r


def fit(job,arrays):
    folder=RUNS/job['id'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():return verify_fit(job)
    m,opt,sched,order,noise=initialize(job);initial_checkpoint=None
    if job['arm']==ARMS[-1]:
        previous=next(j for j in read(REG)['jobs'] if j['direction']==job['direction'] and j['seed_label']==job['seed_label'] and j['arm']==ARMS[1])
        verify_fit(previous);path=RUNS/previous['id']/'model.pt';initial_checkpoint=digest(path)
        m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    cfg=dict(job=job,registration_sha256=digest(REG),initial_FAN_checkpoint_sha256=initial_checkpoint,torch=str(torch.__version__),gpu=torch.cuda.get_device_name())
    history=[];best=None;best_ce=float('inf');best_epoch=0;channel=Channel('cuda');resume=folder/'resume.pt'
    if resume.exists():
        snap=torch.load(resume,map_location='cpu',weights_only=True);assert snap['config']==cfg
        m.load_state_dict(snap['model']);opt.load_state_dict(snap['optimizer']);sched.load_state_dict(snap['scheduler']);restore_rng(snap['rng'],order);noise.set_state(snap['noise'])
        history,best,best_ce,best_epoch=[snap[k] for k in ('history','best','best_ce','best_epoch')];del snap
    else:write(folder/'config.json',cfg)
    x,y=arrays['train']['x'],arrays['train']['y'];vx,vy=arrays['validation']['x'],arrays['validation']['y']
    for ep in range(len(history)+1,job['epoch_limit']+1):
        if ep>job.get('minimum_epochs_before_early_stop',0) and ep-1-best_epoch>=job['early_stop_patience']:break
        t=time.perf_counter();loss=epoch(m,opt,order,noise,channel,job,x,y);scores=predict(m,vx);ce=float(F.cross_entropy(scores,vy));assert math.isfinite(ce)
        if ce<best_ce:best,best_ce,best_epoch=cpu_state(m),ce,ep
        if ep>job.get('scheduler_warmup_epochs',0):sched.step(ce)
        history.append(dict(epoch=ep,updates=ep*job['updates_per_epoch'],training_objective=loss,source_validation_CE=ce,
            source_accuracy_pct=100*float((scores.argmax(1)==vy).float().mean()),
            source_largest_predicted_class_fraction=float(torch.bincount(scores.argmax(1),minlength=10).max()/len(vy)),
            learning_rate=opt.param_groups[0]['lr'],elapsed_seconds=time.perf_counter()-t,finished_at=now()))
        atomic_torch(resume,dict(config=cfg,model=cpu_state(m),optimizer=opt.state_dict(),scheduler=sched.state_dict(),rng=rng_state(order),noise=noise.get_state(),
            history=history,best=best,best_ce=best_ce,best_epoch=best_epoch))
        write_csv(folder/'history.csv',history)
        if ep==1 or ep%5==0:print(now(),job['id'],ep,'/',job['epoch_limit'],'sourceCE',round(ce,6),'best',best_epoch,flush=True)
    atomic_torch(folder/'model.pt',best);chosen=history[best_epoch-1]
    r=dict(status='COMPLETE',job=job,registration_sha256=digest(REG),epochs_completed=len(history),updates=len(history)*job['updates_per_epoch'],
        selected_epoch=best_epoch,source_validation_CE=best_ce,selected_source_accuracy_pct=chosen['source_accuracy_pct'],
        selected_source_largest_class_fraction=chosen['source_largest_predicted_class_fraction'],
        source_collapse_flag=chosen['source_accuracy_pct']<=20 and chosen['source_largest_predicted_class_fraction']>=.95,
        original_anchor_packet_exposures=1600*len(history),network_input_views=1600*len(history)*(2 if job['arm']==ARMS[0] else 1),
        initial_FAN_checkpoint_sha256=initial_checkpoint,sealed_sha256={name:digest(folder/name) for name in ('model.pt','config.json','history.csv')})
    write(folder/'result.json',r);print(now(),'SEALED',job['id'],flush=True)
    return verify_fit(job)


def fit_all():
    p=verified_plan();direction=None;arrays=None
    for job in p['jobs']:
        if (RUNS/job['id']/'result.json').exists():verify_fit(job);continue
        if direction!=job['direction']:
            del arrays;torch.cuda.empty_cache();arrays=source(job['direction']);direction=job['direction']
        fit(job,arrays)
    write(SEAL,dict(status='ALL18_COMPLETE',registration_sha256=digest(REG),sealed_at=now(),fits=[verify_fit(j) for j in p['jobs']]))


def verified_seal():
    p=verified_plan()
    if not SEAL.exists():raise PermissionError('All18 S60-A stages must be sealed')
    seal=read(SEAL);assert seal['status']=='ALL18_COMPLETE' and seal['registration_sha256']==digest(REG)
    assert seal['fits']==[verify_fit(j) for j in p['jobs']]
    return p


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['check','register','fit'])
    {'check':check,'register':register,'fit':fit_all}[parser.parse_args().mode]()
