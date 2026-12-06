"""Isolated source-only performance experiment, never run concurrently with S60."""
from qreview_common import *
import sys,time,statistics,math
sys.path.insert(0,str(ROOT/'research/s60_depth'))
import study as s
from study import torch,np,F,setup,cpu_state,atomic_torch
from s56_common import rng_state
from physical import augmented_views,Channel,generator
from xa.frontends import awgn
from s26_training import learning_rate


def boundary():
    s.verified_seal('B');s.verified_seal('C')
    for phase in ('B','C'):
        if read(s.OUT/phase/'VERIFICATION.json')['status']!='PASS':raise PermissionError('S60 postcheck incomplete')


def update(model,opt,x,y,mode,channel,streams,noise,*,segment=False,prepare=None,objective=None,after_step=None):
    events=[]
    if segment:
        events=[torch.cuda.Event(enable_timing=True) for _ in range(5)];events[0].record()
    if prepare is None:
        views=augmented_views(x,'A2',150,channel,streams) if mode=='A2' else awgn(x,0,50,noise)
        labels=y.repeat(2) if mode=='A2' else y
    else:views,labels=prepare(x,y)
    if segment:events[1].record()
    loss=objective(model,views,labels) if objective else F.cross_entropy(model(views),labels)
    if segment:events[2].record()
    opt.zero_grad(set_to_none=True);loss.backward()
    if segment:events[3].record()
    opt.step()
    if after_step:after_step()
    if segment:events[4].record();torch.cuda.synchronize()
    parts=[events[i].elapsed_time(events[i+1]) for i in range(4)] if segment else None
    return loss.detach(),parts


def main():
    boundary();PUB.mkdir(parents=True,exist_ok=True)
    marker=PUB/'ISOLATED_PROFILE.json'
    if marker.exists():
        prior=read(marker)
        if prior.get('status')!='SOURCE_ONLY_PROFILE_COMPLETE':raise PermissionError('Incomplete profile must be inspected before retrying')
        for file,h in prior['files_sha256'].items():
            if digest(PUB/file)!=h:raise PermissionError('Existing isolated profile changed: '+file)
        return
    job=read(s.old.REG)['jobs'][0];seed=job['seed'];raw=s.old.source_data(0)
    # Input selection is source-only and fixed before timing; no target performance is computed.
    ids=np.random.default_rng(62062).choice(len(raw['train']['y']),64,replace=False)
    x=torch.from_numpy(np.ascontiguousarray(raw['train']['x'][ids])).cuda();y=torch.from_numpy(raw['train']['y'][ids]).cuda()
    vx=torch.from_numpy(np.ascontiguousarray(raw['validation']['x'])).cuda();vy=torch.from_numpy(raw['validation']['y']).cuda();del raw
    records=[];parity=False
    # Verify profiling boundaries do not change the original single-update result.
    setup(seed);m=s.build('H4',seed).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0005)
    mini=dict(seed=seed,batch_unique_packets=64,updates_per_epoch=1,epoch_limit=200)
    native_order=generator(seed);s.old.frozen_a2_epoch(m,opt,native_order,Channel('cuda'),mini,1,x,y);expected=cpu_state(m)
    setup(seed);m=s.build('H4',seed).cuda().train();opt=torch.optim.AdamW(m.parameters(),lr=learning_rate(0,1,200),weight_decay=.0005)
    order=generator(seed);permutation=torch.randperm(len(y),device='cuda',generator=order)
    streams=[generator(s.stable_seed('S51-view',seed,1,n)) for n in range(3)]
    update(m,opt,x[permutation],y[permutation],'A2',Channel('cuda'),streams,generator(seed+1),segment=True)
    assert all(torch.equal(v,cpu_state(m)[k]) for k,v in expected.items());parity=True
    del m,opt,expected;torch.cuda.empty_cache()
    for arm,mode in [('H4','A2'),('FR','A2'),('H4','A'),('FR','A')]:
        setup(seed);model=s.build(arm,seed).cuda().train();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0005)
        channel=Channel('cuda');noise=generator(seed+1);streams=[generator(s.stable_seed('S51-view',seed,1,n)) for n in range(3)]
        for _ in range(3):update(model,opt,x,y,mode,channel,streams,noise)
        torch.cuda.synchronize();stages=[];walls=[]
        for _ in range(10):
            t=time.perf_counter();_,values=update(model,opt,x,y,mode,channel,streams,noise,segment=True);walls.append(time.perf_counter()-t);stages.append(values)
        torch.cuda.synchronize();t=time.perf_counter()
        scores=s.old.baseline.predict(model,vx);ce=F.cross_entropy(scores,vy);torch.cuda.synchronize();validation=time.perf_counter()-t
        checkpoints=[]
        for k in range(3):
            torch.cuda.synchronize();t=time.perf_counter();state=cpu_state(model);snapshot=time.perf_counter()-t
            dest=EXEC/'profile'/f'{arm}_{mode}_{k}_DIAGNOSTIC_ONLY.pt';dest.parent.mkdir(parents=True,exist_ok=True)
            t=time.perf_counter();atomic_torch(dest,dict(model=state,optimizer=opt.state_dict(),rng=rng_state(generator(seed)),best=state))
            checkpoints.append((snapshot,time.perf_counter()-t))
        means=np.mean(np.asarray(stages),axis=0)/1000
        records.append(dict(dataset='TMC',arm=arm,recipe=mode,unique_batch=64,forward_batch=128 if mode=='A2' else 64,
            augmentation_GPU_seconds=float(means[0]),forward_loss_GPU_seconds=float(means[1]),backward_GPU_seconds=float(means[2]),optimizer_GPU_seconds=float(means[3]),
            step_wall_mean_seconds=statistics.mean(walls),source_train_packets=8000,source_validation_wall_seconds=validation,source_validation_packets=len(vy),fit_only_BN_calibration_wall_seconds=0.,
            CPU_model_snapshot_wall_seconds=statistics.mean(p[0] for p in checkpoints),checkpoint_serialization_wall_seconds=statistics.mean(p[1] for p in checkpoints),
            training_steps_per_formal_epoch=125,projected_epoch_wall_seconds=125*statistics.mean(walls)+validation+statistics.mean(sum(p) for p in checkpoints)))
        del model,opt,scores,ce;torch.cuda.empty_cache()
    records.extend(other_sources(seed))
    write_csv(PUB/'ISOLATED_COMPONENT_PROFILE.csv',records)
    write(marker,dict(status='SOURCE_ONLY_PROFILE_COMPLETE',time=now(),GPU=torch.cuda.get_device_name(),torch=str(torch.__version__),
        precision='same FP32, both TF32 flags off',formal_fits_started=0,diagnostic_updates=2+13*len(records),
        exact_profiled_update_matches_frozen_A2=parity,source_freeze_sha256=digest(s.old.original_data.FREEZE),
        profile_code_sha256=digest(Path(__file__)),representative_workloads=len(records),
        no_target_IQ=True,no_selected_weights_replaced=True,
        limits='CUDA events measure elapsed GPU-stream regions, including possible launch gaps, not isolated kernel time; recording and synchronization alter scheduling. Projected epoch is a proxy, not a measured new formal epoch. Snapshot+save are separately measured wall time.',
        files_sha256={'ISOLATED_COMPONENT_PROFILE.csv':digest(PUB/'ISOLATED_COMPONENT_PROFILE.csv')}))


def other_sources(seed):
    sys.path.insert(0,str(OLD))
    import core_models as cm,cohort_data as data,engine as engine,external_baselines as ext
    from ema_kernels import make_ema,calibrated_ema_candidate
    depth=int(read(s.OUT/'B/DEPTH_DECISION.json')['selected']['arm'][1:]);config=cm.configuration(depth);records=[]
    cases=[(ds,arm,mode) for ds in ('ManyRx','ManySig') for arm in ('H','FR') for mode in ('A2','W0')]
    cases += [('TIFS22',m,'native') for m in (ext.b.MA,'Shen-CIS-CE','WaveMLP-adapted')]+[('Fed_N210_to_RTL','WaveMLP-adapted','native')]
    for dataset,arm,mode in cases:
        label=2023 if dataset in ('ManyRx','ManySig') else 5101 if dataset=='TIFS22' else 201
        raw=data.source(dataset,0,label);isexternal=mode=='native';w0=mode=='W0'
        batch=128 if w0 or isexternal and arm=='WaveMLP-adapted' else 32 if arm==ext.b.MA else 64
        count=len(raw['train']['y']);x=torch.from_numpy(np.ascontiguousarray(raw['train']['x'][:batch])).cuda();y=torch.from_numpy(raw['train']['y'][:batch]).cuda()
        vx=torch.from_numpy(np.ascontiguousarray(raw['validation']['x'])).cuda();vy=torch.from_numpy(raw['validation']['y']).cuda();vr=torch.from_numpy(raw['validation']['rx']).cuda()
        tx=torch.from_numpy(np.ascontiguousarray(raw['train']['x'])).cuda() if w0 else None;del raw
        setup(seed);model=(ext.External(arm,seed) if isexternal else cm.build(config,seed,dataset,arm=='FR')).cuda().train()
        opt=torch.optim.SGD(model.parameters(),lr=.001,momentum=.9) if arm=='Shen-CIS-CE' else torch.optim.Adam(model.parameters(),lr=.0003 if arm==ext.b.MA else .001,weight_decay=.001 if w0 else 0.) if isexternal or w0 else torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0005)
        channel=Channel('cuda');noise=generator(seed+1);streams=[generator(s.stable_seed('S51-view',seed,1,n)) for n in range(3)]
        ema=make_ema(model) if w0 else None
        def prepare(a,b):
            if w0 or arm=='WaveMLP-adapted':return a,b
            if arm==ext.b.MA:return ext.b.pair_views(channel,a,noise),b.repeat(2)
            if arm=='Shen-CIS-CE':return awgn(a,0,49,noise),b
            values,n=cm.transformed(a,config,seed,1,streams);return values,b.repeat(n)
        def objective(m,a,b):
            if arm==ext.b.MA:
                logits,z=m.native(ext.b.spectrum(a));return ext.b.pair_loss(logits,z,b)
            return F.cross_entropy(m(a),b)
        extra=(lambda:ema.update_parameters(model)) if w0 else None
        for _ in range(3):update(model,opt,x,y,mode,channel,streams,noise,prepare=prepare,objective=objective,after_step=extra)
        torch.cuda.synchronize();stages=[];walls=[]
        for _ in range(10):
            t=time.perf_counter();_,parts=update(model,opt,x,y,mode,channel,streams,noise,segment=True,prepare=prepare,objective=objective,after_step=extra)
            stages.append(parts);walls.append(time.perf_counter()-t)
        bn_time=0.;candidate=model
        if w0:
            torch.cuda.synchronize();t=time.perf_counter();candidate,_=calibrated_ema_candidate(ema,(b for b in tx.split(128)),role='fit_train');torch.cuda.synchronize();bn_time=time.perf_counter()-t
        torch.cuda.synchronize();t=time.perf_counter();scores=engine.predict(candidate,vx);ce=engine.rx_ce(scores,vy,vr);torch.cuda.synchronize();validation=time.perf_counter()-t
        torch.cuda.synchronize();t=time.perf_counter();state=cpu_state(model);snapshot=time.perf_counter()-t
        path=EXEC/'profile'/f'{dataset}_{arm}_{mode}_DIAGNOSTIC_ONLY.pt';path.parent.mkdir(parents=True,exist_ok=True)
        t=time.perf_counter();atomic_torch(path,dict(model=state,optimizer=opt.state_dict(),best={k:v.clone() for k,v in state.items()},ema=ema.state_dict() if w0 else None));save=time.perf_counter()-t
        means=np.mean(np.asarray(stages),axis=0)/1000;steps=math.ceil(count/batch)
        records.append(dict(dataset=dataset,arm=arm,recipe=mode,unique_batch=batch,forward_batch=2*batch if mode=='A2' or arm==ext.b.MA else batch,
            augmentation_GPU_seconds=float(means[0]),forward_loss_GPU_seconds=float(means[1]),backward_GPU_seconds=float(means[2]),optimizer_GPU_seconds=float(means[3]),
            step_wall_mean_seconds=statistics.mean(walls),source_train_packets=count,source_validation_wall_seconds=validation,source_validation_packets=len(vy),fit_only_BN_calibration_wall_seconds=bn_time,
            CPU_model_snapshot_wall_seconds=snapshot,checkpoint_serialization_wall_seconds=save,training_steps_per_formal_epoch=steps,
            projected_epoch_wall_seconds=steps*statistics.mean(walls)+bn_time+validation+snapshot+save))
        resolved=path.resolve();assert resolved.is_relative_to((EXEC/'profile').resolve());resolved.unlink()
        del model,opt,x,y,vx,vy,vr,tx,ema,candidate,scores,state;torch.cuda.empty_cache()
    return records


if __name__=='__main__':main()
