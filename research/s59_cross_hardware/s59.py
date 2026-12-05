"""S59-B: fixed, source-only A2 training; all 24 checkpoints gate target evaluation."""
from pathlib import Path
import os, sys, json, csv, math, time, subprocess, hashlib
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'research/s56_shen_w0'))
from s56_common import (torch,np,F,setup,now,read,write,write_csv,digest,array_sha,
                        cpu_state,state_sha,atomic_torch,rng_state,restore_rng)
sys.path.insert(0,str(ROOT/'research/s51_physics'))
from train_final import train_epoch as a2_epoch
from physical import Channel,augmented_views,generator,rotate,FS
from run_experiment import build as core_build
from cm_lp_fr import shared_hash,stable_seed,convolution_accounting
from xa.frontends import band_limit,rms_normalize
from xa.models import ShenCISPipeline
import h5py

EXEC=Path('D:/crossatten/.execution-s59b')
PUB=HERE/'evidence'
OUT=HERE/'results'
RUNS=EXEC/'runs'
AUDIT=ROOT/'research/s59_federated_audit'
FREEZE=PUB/'S59_DATA_FREEZE.json'
REG=PUB/'S59_REGISTRATION.json'
AUTH=PUB/'S59_AUTHOR_AUTHORIZATION.json'
SEAL=PUB/'S59_ALL_FITS_SEAL.json'
ARMS=('HStem-MHA','CM-LP-FR-MHA','Long-Patch-MHA','Shen-CE-common-band')
DIRECTIONS={'N210_to_RTL':('N210_A','RTL'),'RTL_to_N210':('RTL','N210_A')}
FILES={'N210_A':'test/n210_A_test.h5','RTL':'test/rtl_test.h5'}
RAW=Path('D:/crossatten/data/federated_tifs2024/tifs_2024_dataset')
SEEDS=(201,202,203)


class ShenCE(torch.nn.Module):
    """Existing common-band Shen-CE adapter with the original ten-class output."""
    def __init__(self):
        super().__init__()
        self.encoder=ShenCISPipeline(head='flatten',input_fmax=None,num_classes=10)
    def forward(self,x):
        return self.encoder(band_limit(rms_normalize(x),62500.,fs=1e6))


def build(arm,seed):
    if arm not in ARMS:raise ValueError(arm)
    if arm!=ARMS[-1]:return core_build(arm,seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return ShenCE()


def event(**values):
    EXEC.mkdir(parents=True,exist_ok=True)
    with (EXEC/'ACCESS.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps(dict(time=now(),**values))+'\n')


def exclusive():
    from contextlib import contextmanager
    @contextmanager
    def lock():
        EXEC.mkdir(parents=True,exist_ok=True)
        with (EXEC/'runner.lock').open('a+b') as f:
            if f.seek(0,2)==0:f.write(b'0');f.flush()
            f.seek(0)
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            try:yield
            finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
    return lock()


def audit_rows():
    path=AUDIT/'evidence/PROPOSED_ROW_ROLES.csv'
    rows=list(csv.DictReader(path.open(encoding='utf-8')))
    assert len(rows)==10000
    return rows


def prepare():
    if FREEZE.exists():return read(FREEZE)
    PUB.mkdir(parents=True,exist_ok=True)
    assert read(AUDIT/'evidence/VERIFICATION.json')['status']=='PASS'
    rows=audit_rows();manifest=read(AUDIT/'evidence/ARCHIVE_MANIFEST.json')
    expected={m['member'].split('tifs_2024_dataset/',1)[1]:m['sha256'] for m in manifest['members']}
    arrays={}
    for rx,file in FILES.items():
        path=RAW/file
        assert digest(path)==expected[file]
        arrays[rx]={}
        with h5py.File(path,'r') as f:
            for role,declared,size in [('train','source_train',1600),('validation','source_validation',400)]:
                selected=sorted((r for r in rows if r['file']==file and r['proposed_global_role']==declared),key=lambda r:int(r['hdf_row']))
                ids=np.asarray([int(r['hdf_row']) for r in selected],dtype=np.int64)
                assert len(ids)==size
                x=np.asarray(f['data'][ids],dtype=np.float32).reshape(size,2,8192)
                y=np.asarray([int(r['class_index']) for r in selected],dtype=np.int64)
                assert np.isfinite(x).all() and np.array_equal(np.bincount(y,minlength=10),np.full(10,size//10))
                for v,r in zip(x,selected,strict=True):assert array_sha(v)==r['iq_float32_sha256']
                folder=EXEC/'source'/rx/role;folder.mkdir(parents=True,exist_ok=True)
                paths={}
                for key,v in [('x',x),('y',y),('rows',ids)]:
                    p=folder/(key+'.npy');np.save(p,v,allow_pickle=False)
                    paths[key]={'path':str(p),'sha256':digest(p)}
                arrays[rx][role]={'packets':size,'arrays':paths}
                event(stage='prepare_source',rx=rx,role=role,packets=size)
    source_ledger=[r for r in rows if r['proposed_global_role']!='held_out_test']
    target_ledger=[r for r in rows if r['proposed_global_role']=='held_out_test']
    write_csv(PUB/'S59_SOURCE_PACKETS.csv',source_ledger)
    write_csv(PUB/'S59_TARGET_PACKETS.csv',target_ledger)
    write(FREEZE,dict(status='SOURCE_CACHES_AND_ROW_ROLES_FROZEN',arrays=arrays,
        raw_root=str(RAW),raw_file_sha256={file:expected[file] for file in FILES.values()},
        archive_sha256=manifest['archive_sha256'],audit_proposed_rows_sha256=digest(AUDIT/'evidence/PROPOSED_ROW_ROLES.csv'),
        source_ledger_sha256=digest(PUB/'S59_SOURCE_PACKETS.csv'),target_ledger_sha256=digest(PUB/'S59_TARGET_PACKETS.csv'),
        unused_locations=['N210_B','N210_C','N210_D'],sample_rate_hz=1000000,bandwidth_hz=125000,
        sample_rate_basis='S59-A waveform period1024 and occupied bandwidth plus official loader; not explicit HDF attribute',
        complex_samples=8192,no_extra_CFO_correction=True,strict_event_independence_proven=False,
        source_validation_is_independent_RX=False,target_model_metrics_accessed=False))
    return read(FREEZE)


def source(direction):
    if direction not in DIRECTIONS:raise PermissionError('Unregistered direction')
    rx=DIRECTIONS[direction][0];freeze=read(FREEZE);parts={}
    for role,item in freeze['arrays'][rx].items():
        values={}
        for key,file in item['arrays'].items():
            p=Path(file['path']).resolve()
            assert p==EXEC/'source'/rx/role/(key+'.npy') and digest(p)==file['sha256']
            values[key]=torch.from_numpy(np.load(p,allow_pickle=False)).cuda()
        parts[role]=values
        event(stage='source_IQ',direction=direction,rx=rx,role=role,packets=item['packets'])
    return parts


def target(direction):
    if not SEAL.exists():raise PermissionError('All24 checkpoint seal required before any target-model access')
    verified_seal();rx=DIRECTIONS[direction][1];file=FILES[rx]
    selected=sorted((r for r in audit_rows() if r['file']==file and r['proposed_global_role']=='held_out_test'),key=lambda r:int(r['hdf_row']))
    ids=np.asarray([int(r['hdf_row']) for r in selected],dtype=np.int64)
    assert len(ids)==3000 and digest(RAW/file)==read(FREEZE)['raw_file_sha256'][file]
    with h5py.File(RAW/file,'r') as f:x=np.asarray(f['data'][ids],dtype=np.float32).reshape(3000,2,8192)
    for v,r in zip(x,selected,strict=True):assert array_sha(v)==r['iq_float32_sha256']
    y=np.asarray([int(r['class_index']) for r in selected],dtype=np.int64)
    event(stage='target_IQ_after_all24_seal',direction=direction,rx=rx,packets=3000,seal_sha256=digest(SEAL))
    return dict(x=torch.from_numpy(x).cuda(),y=y,rows=ids,raw_labels=np.asarray([int(r['raw_label']) for r in selected]))


@torch.inference_mode()
def predict(model,x,batch=128):
    model.eval()
    return torch.cat([model(v) for v in x.split(batch)])


def jobs():
    result=[]
    for direction in DIRECTIONS:
        for label in SEEDS:
            seed=stable_seed('S59-B-A2',direction,label)
            shared=[]
            for arm in ARMS:
                m=build(arm,seed)
                j=dict(id=f'{direction}__{arm}__s{label}',direction=direction,source_rx=DIRECTIONS[direction][0],
                    target_rx=DIRECTIONS[direction][1],arm=arm,seed_label=label,seed=seed,
                    parameters=sum(p.numel() for p in m.parameters()),initial_full_sha256=state_sha(m),
                    shared_initial_sha256=shared_hash(m) if arm!=ARMS[-1] else None,
                    epoch_limit=200,batch_unique_packets=64,updates_per_epoch=25,update_limit=5000,
                    train_packets=1600,validation_packets=400,target_packets=3000)
                if arm!=ARMS[-1]:
                    tok=m.net.embedder.cnn_stem.tokenize
                    j['tokenizer_conv_macs']=sum(r['macs'] for r in convolution_accounting(tok))
                    shared.append(j['shared_initial_sha256'])
                else:j['tokenizer_conv_macs']=None
                result.append(j)
                del m
            assert len(set(shared))==1
    assert len(result)==24 and sum(j['update_limit'] for j in result)==120000
    assert [next(j['tokenizer_conv_macs'] for j in result if j['arm']==arm) for arm in ARMS[:3]]==[42467328,42467328,2916352]
    return result


def initialize(job):
    setup(job['seed']);model=build(job['arm'],job['seed']).cuda()
    assert sum(p.numel() for p in model.parameters())==job['parameters']
    assert state_sha(model)==job['initial_full_sha256']
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0005)
    return model,optimizer,generator(job['seed'])


def check():
    prepare();matrix=jobs();checks={}
    assert FS==1000000
    sys.path.insert(0,str(ROOT/'research/s58_shen_a2'))
    import s58 as unused_s58
    parent=read(ROOT/'research/s58_shen_a2/evidence/S58_REGISTRATION.json')
    for p,h in parent['code_sha256'].items():assert digest(p)==h,p
    probe=torch.zeros(2,2,8192,device='cuda');probe[:,0]=1
    shifted=rotate(probe,150.,0.)
    z=torch.complex(shifted[:,0],shifted[:,1]);phase=torch.angle(z[:,1:]*z[:,:-1].conj())
    inferred=float(phase.mean()*FS/(2*math.pi));assert abs(inferred-150)<.01
    direction=next(iter(DIRECTIONS));real=source(direction)
    x=real['train']['x'][:64];y=real['train']['y'][:64]
    # Match S58's complete architecture state for an identical initialization seed.
    seed=matrix[0]['seed'];a=build(ARMS[0],seed);b=unused_s58.build(seed)
    assert state_sha(a)==state_sha(b);del a,b
    augment_hashes=[]
    for arm in ARMS:
        job=next(j for j in matrix if j['arm']==arm)
        model,opt,order=initialize(job)
        streams=[generator(stable_seed('S51-view',job['seed'],1,n)) for n in range(3)]
        views=augmented_views(x,'A2',150,Channel('cuda'),streams)
        augment_hashes.append(array_sha(views.cpu().numpy()))
        assert views.shape==(128,2,8192) and not torch.equal(*views.chunk(2))
        output=model(views);assert output.shape==(128,10)
        F.cross_entropy(output,y.repeat(2)).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        checks[arm]={'parameters':job['parameters'],'full_batch_finite_gradients':True}
        del model,opt,order,views,output
        torch.cuda.empty_cache()
    assert len(set(augment_hashes))==1
    job=dict(matrix[0],batch_unique_packets=4,updates_per_epoch=2)
    model,opt,order=initialize(job);smallx=x[:8];smally=y[:8]
    a2_epoch(model,opt,order,Channel('cuda'),job,1,smallx,smally)
    path=EXEC/'engineering_resume.pt'
    atomic_torch(path,dict(model=cpu_state(model),optimizer=opt.state_dict(),rng=rng_state(order)))
    expected_loss=a2_epoch(model,opt,order,Channel('cuda'),job,2,smallx,smally);expected=cpu_state(model)
    saved=torch.load(path,map_location='cpu',weights_only=True)
    model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);restore_rng(saved['rng'],order)
    assert a2_epoch(model,opt,order,Channel('cuda'),job,2,smallx,smally)==expected_loss
    assert all(torch.equal(v,expected[k]) for k,v in cpu_state(model).items())
    del model,opt,order,real,x,y,smallx,smally,expected,saved;torch.cuda.empty_cache()
    denied=0
    for d in DIRECTIONS:
        try:target(d)
        except PermissionError:denied+=1
        else:raise AssertionError('Target access before seal was permitted')
    # Fixed source-only learning check, not a search: one paired seed, ten epochs per source.
    convergence=[]
    for d in DIRECTIONS:
        job=next(j for j in matrix if j['direction']==d and j['arm']==ARMS[0] and j['seed_label']==201)
        arrays=source(d);model,opt,order=initialize(job);channel=Channel('cuda')
        before=float(F.cross_entropy(predict(model,arrays['validation']['x']),arrays['validation']['y']))
        history=[]
        for epoch in range(1,11):
            train_ce=a2_epoch(model,opt,order,channel,job,epoch,arrays['train']['x'],arrays['train']['y'])
            scores=predict(model,arrays['validation']['x']);ce=float(F.cross_entropy(scores,arrays['validation']['y']))
            history.append(dict(direction=d,epoch=epoch,source_validation_ce=ce,training_view_ce=train_ce,
                source_accuracy_pct=100*float((scores.argmax(1)==arrays['validation']['y']).float().mean())))
            print(now(),'SOURCE CHECK',d,epoch,'/10 CE',round(ce,6),flush=True)
        assert all(math.isfinite(r['source_validation_ce']) for r in history)
        convergence.append({'direction':d,'initial_source_ce':before,'minimum_source_ce':min(r['source_validation_ce'] for r in history),
            'last_source_ce':history[-1]['source_validation_ce'],'minimum_source_ce_below_initial':min(r['source_validation_ce'] for r in history)<before,
            'meaning':'short source learnability check; not proof of full200 convergence'})
        write_csv(PUB/f'S59_SOURCE_CHECK_{d}.csv',history)
        del model,opt,order,arrays,scores;torch.cuda.empty_cache()
    write(PUB/'S59_ENGINEERING.json',dict(status='PASS',models=checks,source_learning_checks=convergence,
        source_diagnostic_updates=500,source_diagnostic_fits=2,diagnostic_weights_discarded=True,
        inferred_150Hz_rotation_hz=inferred,input_complex_length=8192,source_only_checks=True,
        paired_augmentation_sha256=augment_hashes[0],optimizer_RNG_model_resume_exact=True,
        negative_target_checks=denied,full_batch_views=128,parameters_and_tokenizer_macs_verified=True,
        no_EMA=True,no_BN_recalibration=True,parent_S58_registration_sha256=digest(ROOT/'research/s58_shen_a2/evidence/S58_REGISTRATION.json')))
    print('S59-B entry checks complete; target metrics unopened',flush=True)


def dependencies():
    paths=set(HERE.glob('*.py'))
    for module in list(sys.modules.values()):
        p=getattr(module,'__file__',None)
        if p:
            p=Path(p).resolve()
            if p.suffix=='.py' and p.is_file() and p.is_relative_to(ROOT):paths.add(p)
    return {str(p.resolve()):digest(p) for p in sorted(paths)}


def register():
    if REG.exists():return verified_plan()
    engineering=read(PUB/'S59_ENGINEERING.json');assert engineering['status']=='PASS'
    matrix=jobs()
    authority='2026-12-05 explicit user authorization: S59-B N210/RTL, four fixed models x2directions x3seeds, A2 inherited from frozen S58, launch after source/interface checks without further permission'
    write(REG,dict(status='FROZEN_AUTHORIZED',registered_at=now(),base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        authority=authority,jobs=matrix,formal_fits=24,maximum_updates=120000,
        original_packet_exposures=7680000,augmented_view_exposures=15360000,
        source_check_updates_excluded_from_formal_budget=500,
        recipe=read(ROOT/'research/s58_shen_a2/evidence/S58_REGISTRATION.json')['recipe'],
        source_validation='earliest minimum clean source TX-equal CE; no early stopping',
        precision='FP32, cuDNN and matmul TF32 both off',all_four_use_identical_A2_AdamW_budget=True,
        Shen_CE_scope='single-source non-adversarial common-band CIS CNN; same A2/AdamW comparison adapter, not original native optimizer replication',
        evaluation_gate='all24 complete200-epoch selected source-only checkpoints sealed before target-model access',
        target_labels_used_for_training=False,target_unlabeled_IQ_used_for_training_or_BN=False,
        source_validation_is_independent_RX=False,strict_event_isolation_proven=False,manuscript_modified=False,
        unused_locations=['N210_B','N210_C','N210_D'],
        data_freeze_sha256=digest(FREEZE),engineering_sha256=digest(PUB/'S59_ENGINEERING.json'),
        protocol_sha256=digest(HERE/'S59_PROTOCOL.zh-CN.md'),code_sha256=dependencies(),
        uncertainty='three paired seed gains per direction; seed SD/range and descriptive paired-seed bootstrap, conditional on two fixed RX, not RX-population inference'))
    write(AUTH,dict(author_confirmed=True,author='user in current conversation',authorized_at=now(),authority=authority,registration_sha256=digest(REG)))
    write_csv(PUB/'S59_TRAINING_MATRIX.csv',matrix)
    print('Authorized and frozen24 fits /120000 formal updates',flush=True)


def verified_plan():
    p=read(REG);a=read(AUTH)
    assert p['status']=='FROZEN_AUTHORIZED' and a['author_confirmed'] and a['registration_sha256']==digest(REG)
    assert len(p['jobs'])==24 and digest(FREEZE)==p['data_freeze_sha256']
    assert digest(PUB/'S59_ENGINEERING.json')==p['engineering_sha256']
    assert digest(HERE/'S59_PROTOCOL.zh-CN.md')==p['protocol_sha256']
    for file,h in p['code_sha256'].items():assert digest(file)==h,file
    return p


def verify_fit(job):
    folder=RUNS/job['id'];r=read(folder/'result.json')
    assert r['status']=='COMPLETE' and r['job']==job and r['registration_sha256']==digest(REG)
    assert r['epochs_completed']==200 and r['updates']==5000
    for name,h in r['sealed_sha256'].items():assert digest(folder/name)==h
    return r


def fit(job,arrays):
    folder=RUNS/job['id'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():return verify_fit(job)
    model,opt,order=initialize(job);channel=Channel('cuda')
    cfg=dict(job=job,registration_sha256=digest(REG),torch=str(torch.__version__),gpu=torch.cuda.get_device_name())
    resume=folder/'resume.pt';history=[];best=None;best_ce=float('inf');best_epoch=0
    if resume.exists():
        snapshot=torch.load(resume,map_location='cpu',weights_only=True);assert snapshot['config']==cfg
        model.load_state_dict(snapshot['model']);opt.load_state_dict(snapshot['optimizer']);restore_rng(snapshot['rng'],order)
        history,best,best_ce,best_epoch=[snapshot[k] for k in ('history','best','best_ce','best_epoch')]
        event(stage='resume',job=job['id'],completed_epoch=len(history));del snapshot
    else:write(folder/'config.json',cfg)
    tr,va=arrays['train'],arrays['validation']
    if not history:
        captured=[]
        hook=model.register_forward_pre_hook(lambda module,args:captured.append(array_sha(args[0].detach().cpu().numpy())) if not captured else None)
    for epoch in range(len(history)+1,201):
        started=time.perf_counter();loss=a2_epoch(model,opt,order,channel,job,epoch,tr['x'],tr['y'])
        if epoch==1:
            hook.remove();write(folder/'first_augmented_batch.json',dict(sha256=captured[0],original_batch=64,augmented_batch=128))
        scores=predict(model,va['x']);ce=float(F.cross_entropy(scores,va['y']));assert math.isfinite(ce)
        if ce<best_ce:best,best_ce,best_epoch=cpu_state(model),ce,epoch
        history.append(dict(epoch=epoch,updates=epoch*25,training_view_CE=loss,source_validation_CE=ce,
            source_accuracy_pct=100*float((scores.argmax(1)==va['y']).float().mean()),
            learning_rate=opt.param_groups[0]['lr'],elapsed_seconds=time.perf_counter()-started,finished_at=now()))
        atomic_torch(resume,dict(config=cfg,model=cpu_state(model),optimizer=opt.state_dict(),rng=rng_state(order),
            history=history,best=best,best_ce=best_ce,best_epoch=best_epoch))
        write_csv(folder/'history.csv',history)
        if epoch==1 or epoch%5==0:print(now(),job['id'],epoch,'/200 sourceCE',round(ce,6),'best',best_epoch,flush=True)
    atomic_torch(folder/'model.pt',best)
    write(folder/'result.json',dict(status='COMPLETE',job=job,registration_sha256=digest(REG),epochs_completed=200,updates=5000,
        selected_epoch=best_epoch,source_validation_CE=best_ce,finished_at=now(),
        sealed_sha256={name:digest(folder/name) for name in ('model.pt','config.json','history.csv','first_augmented_batch.json')}))
    print(now(),'SEALED',job['id'],flush=True)
    return verify_fit(job)


def fit_all():
    plan=verified_plan();arrays=None;direction=None
    for job in plan['jobs']:
        if (RUNS/job['id']/'result.json').exists():verify_fit(job);continue
        if direction!=job['direction']:
            del arrays;torch.cuda.empty_cache();arrays=source(job['direction']);direction=job['direction']
        fit(job,arrays)
    fits=[verify_fit(j) for j in plan['jobs']]
    for d in DIRECTIONS:
        for seed in SEEDS:
            values=[read(RUNS/j['id']/'first_augmented_batch.json')['sha256'] for j in plan['jobs'] if j['direction']==d and j['seed_label']==seed]
            assert len(set(values))==1
    write(SEAL,dict(status='ALL24_COMPLETE',registration_sha256=digest(REG),sealed_at=now(),fits=fits))
    print('All24 complete200-epoch checkpoints sealed; target evaluation permitted',flush=True)


def verified_seal():
    plan=verified_plan()
    if not SEAL.exists():raise PermissionError('All24 fits seal required')
    seal=read(SEAL);assert seal['status']=='ALL24_COMPLETE' and seal['registration_sha256']==digest(REG)
    assert seal['fits']==[verify_fit(j) for j in plan['jobs']]
    return plan


if __name__=='__main__':
    sys.path.insert(0,str(ROOT/'research/s58_shen_a2'))
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('prepare','check','register','fit'))
    action=parser.parse_args().mode
    with exclusive():{'prepare':prepare,'check':check,'register':register,'fit':fit_all}[action]()
