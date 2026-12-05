"""Generic final-core trainer with exact epoch recovery and independent cohort seals."""
from c61_common import *
import core_models as cm
from core_models import torch,np,F,setup,cpu_state,state_sha,rng_state,restore_rng
import cohort_data as data
import time,math,csv


def gpu(raw):return {role:{k:torch.from_numpy(np.ascontiguousarray(v)).cuda() for k,v in p.items() if k in ('x','y','rx')} for role,p in raw.items()}


@torch.inference_mode()
def predict(m,x):
    m.eval();return torch.cat([m(b) for b in x.split(128)])


def rx_ce(scores,y,rx):return float(torch.stack([F.cross_entropy(scores[rx==r],y[rx==r]) for r in torch.unique(rx)]).mean())


def job(phase,dataset,fold,label,seed,c,*,control=False,mode=None):
    mode=mode or c['augmentation'];epochs=40 if mode=='W0' else 200
    ident=f'{phase}_{dataset}_f{fold}_s{label}_{"FR" if control else "H"}_{semantic(c)[:10]}_{mode}'
    return dict(id=ident,phase=phase,dataset=dataset,fold=fold,seed_label=label,seed=seed,config=c,control=control,mode=mode,
        epochs=epochs,batch=128 if mode=='W0' else 64,selection='earliest minimum clean source RX-equal CE',precision='FP32, both TF32 off')


def freeze(phase,jobs):
    path=PUB/(phase+'_REGISTRATION.json')
    if path.exists():
        p=read(path);assert p['jobs']==jobs
        for file,h in p['code_sha256'].items():assert digest(file)==h,file
        return p
    p=dict(status='FROZEN_AUTHORIZED',phase=phase,authority='User supplied single-main-dataset convergence and reuse instruction',registered_at=now(),jobs=jobs,
        parent_registration_sha256=digest(REG),code_sha256={str(f):digest(f) for f in sorted(HERE.glob('*.py'))})
    write(path,p);return p


def verify_fit(j):
    folder=RUNS/j['id'];r=read(folder/'result.json');assert r['job']==j and r['status']=='COMPLETE'
    assert r['epochs_completed']==j['epochs']
    assert r['phase_registration_sha256']==digest(PUB/(j['phase']+'_REGISTRATION.json'))
    for f,h in r['sealed_sha256'].items():assert digest(folder/f)==h
    return r


def fit(j,arrays):
    folder=RUNS/j['id'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():return verify_fit(j)
    if 'reuse_checkpoint' in j:
        import shutil
        path=Path(j['reuse_checkpoint']);assert digest(path)==j['reuse_checkpoint_sha256']
        # Structural identity is checked against the actual state dict, not method names.
        model=cm.build(j['config'],j['seed'],j['dataset'],j['control'])
        state=torch.load(path,map_location='cpu',weights_only=True);model.load_state_dict(state,strict=True)
        # A new record preserves the original checkpoint and does not claim new training.
        shutil.copyfile(path,folder/'model.pt')
        write(folder/'config.json',dict(job=j,reuse=True,origin_sha256=digest(path)))
        write_csv(folder/'history.csv',[dict(epoch=0,reused_checkpoint=str(path),optimizer_updates_in_this_phase=0)])
        write(folder/'result.json',dict(status='COMPLETE',job=j,epochs_completed=j['epochs'],phase_registration_sha256=digest(PUB/(j['phase']+'_REGISTRATION.json')),
            inherited_complete_budget=True,new_optimizer_updates=0,reused_origin=str(path),
            sealed_sha256={f:digest(folder/f) for f in ('config.json','history.csv','model.pt')}))
        return verify_fit(j)
    setup(j['seed']);m=cm.build(j['config'],j['seed'],j['dataset'],j['control']).cuda()
    w0=j['mode']=='W0';opt=(torch.optim.Adam(m.parameters(),lr=.001,weight_decay=.001) if w0 else torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0005))
    order=cm.s.generator(j['seed']);noise=cm.s.generator(j['seed']+1)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.1,patience=5,min_lr=1e-6) if w0 else None
    from ema_kernels import make_ema,calibrated_ema_candidate
    ema=make_ema(m) if w0 else None
    cfg=dict(job=j,phase_registration_sha256=digest(PUB/(j['phase']+'_REGISTRATION.json')),initial_full_sha256=state_sha(m),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
    history=[];best=None;best_ce=float('inf');best_epoch=0;resume=folder/'resume.pt'
    if resume.exists():
        snap=torch.load(resume,map_location='cpu',weights_only=True);assert snap['config']==cfg
        m.load_state_dict(snap['model']);opt.load_state_dict(snap['optimizer']);restore_rng(snap['rng'],order);noise.set_state(snap['noise'])
        if w0:ema.load_state_dict(snap['ema']);scheduler.load_state_dict(snap['scheduler'])
        history,best,best_ce,best_epoch=[snap[k] for k in ('history','best','best_ce','best_epoch')];del snap
    else:write(folder/'config.json',cfg)
    tr,va=arrays['train'],arrays['validation'];steps=math.ceil(len(tr['y'])/j['batch'])
    from s26_training import learning_rate
    from xa.frontends import awgn
    for ep in range(len(history)+1,j['epochs']+1):
        started=time.perf_counter();m.train();total=torch.zeros((),device='cuda');views_seen=0
        streams=[cm.s.generator(cm.s.stable_seed('S51-view',j['seed'],ep,n)) for n in range(3)]
        for step,ids in enumerate(torch.randperm(len(tr['y']),device='cuda',generator=order).split(j['batch'])):
            if not w0:opt.param_groups[0]['lr']=learning_rate((ep-1)*steps+step,steps,j['epochs'])
            if w0:views,n=tr['x'][ids],1
            elif j['mode']=='A':views,n=awgn(tr['x'][ids],0,50,noise),1
            else:views,n=cm.transformed(tr['x'][ids],dict(j['config'],augmentation=j['mode']),j['seed'],ep,streams)
            loss=F.cross_entropy(m(views),tr['y'][ids].repeat(n));assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if w0:ema.update_parameters(m)
            total+=loss.detach()*len(ids);views_seen+=len(views)
        if w0:
            candidate,_=calibrated_ema_candidate(ema,(tr['x'][ids] for ids in torch.arange(len(tr['y']),device='cuda').split(128)),role='fit_train')
            scores=predict(candidate,va['x'])
        else:candidate=m;scores=predict(m,va['x'])
        ce=rx_ce(scores,va['y'],va['rx']);assert math.isfinite(ce)
        if ce<best_ce:best,best_ce,best_epoch=cpu_state(candidate),ce,ep
        if w0:scheduler.step(ce)
        history.append(dict(epoch=ep,updates=ep*steps,training_CE=float(total/len(tr['y'])),source_RX_equal_CE=ce,
            source_accuracy_pct=100*float((scores.argmax(1)==va['y']).float().mean()),network_input_views=views_seen,
            original_packet_exposures=len(tr['y']),elapsed_seconds=time.perf_counter()-started,lr=opt.param_groups[0]['lr'],time=now()))
        atomic_torch(resume,dict(config=cfg,model=cpu_state(m),optimizer=opt.state_dict(),rng=rng_state(order),noise=noise.get_state(),
            ema=ema.state_dict() if w0 else None,scheduler=scheduler.state_dict() if w0 else None,history=history,best=best,best_ce=best_ce,best_epoch=best_epoch))
        write_csv(folder/'history.csv',history);write(EXEC/'LIVE.json',dict(id=j['id'],epoch=ep,epochs=j['epochs'],time=now()))
        if ep==1 or ep%5==0:print(now(),j['id'],ep,round(ce,6),flush=True)
        if w0:del candidate
    atomic_torch(folder/'model.pt',best)
    write(folder/'result.json',dict(status='COMPLETE',job=j,epochs_completed=len(history),phase_registration_sha256=cfg['phase_registration_sha256'],
        selected_epoch=best_epoch,source_RX_equal_CE=best_ce,source_accuracy_pct=history[best_epoch-1]['source_accuracy_pct'],
        updates=steps*len(history),original_packet_exposures=sum(r['original_packet_exposures'] for r in history),
        network_input_views=sum(r['network_input_views'] for r in history),
        sealed_sha256={f:digest(folder/f) for f in ('config.json','history.csv','model.pt')}))
    return verify_fit(j)


def train(phase,jobs):
    freeze(phase,jobs);key=None;arrays=None
    for j in jobs:
        if (RUNS/j['id']/'result.json').exists():verify_fit(j);continue
        k=j['dataset'],j['fold'],j['seed_label']
        if key!=k:
            del arrays;torch.cuda.empty_cache();arrays=gpu(data.source(*k));key=k
        fit(j,arrays)
    seal=PUB/(phase+'_ALL_FITS_SEAL.json')
    if not seal.exists():write(seal,dict(status='ALL_COMPLETE',registration_sha256=digest(PUB/(phase+'_REGISTRATION.json')),fits=[verify_fit(j) for j in jobs],time=now()))
    else:assert read(seal)['fits']==[verify_fit(j) for j in jobs]
    return seal


def evaluate(phase,jobs):
    from sklearn.metrics import f1_score,confusion_matrix
    seal=PUB/(phase+'_ALL_FITS_SEAL.json');assert read(seal)['fits']==[verify_fit(j) for j in jobs]
    folder=OUT/phase;folder.mkdir(parents=True,exist_ok=True);marker=folder/'EVALUATION_SEAL.json'
    if marker.exists():
        for f,h in read(marker)['files_sha256'].items():assert digest(folder/f)==h
        return
    rows=[]
    for dataset,fold in sorted({(j['dataset'],j['fold']) for j in jobs}):
        raw=data.target(dataset,fold,seal)
        for j in [j for j in jobs if (j['dataset'],j['fold'])==(dataset,fold)]:
            setup(j['seed']);m=cm.build(j['config'],j['seed'],dataset,j['control']).cuda().eval()
            m.load_state_dict(torch.load(RUNS/j['id']/'model.pt',map_location='cpu',weights_only=True))
            for task,p in raw.items():
                scores=[]
                for x in np.array_split(p['x'],math.ceil(len(p['y'])/128)):
                    scores.append(predict(m,torch.from_numpy(np.ascontiguousarray(x)).cuda()).cpu().numpy())
                logits=np.concatenate(scores);pred=logits.argmax(1);assert np.isfinite(logits).all()
                np.savez_compressed(folder/(j['id']+'_'+task+'.npz'),logits=logits,pred=pred,y=p['y'],ids=p['ids'],rx=p['rx'])
                for rx in np.unique(p['rx']):
                    mask=p['rx']==rx;y=p['y'][mask];pr=pred[mask]
                    rows.append(dict(id=j['id'],dataset=dataset,fold=fold,seed=j['seed_label'],arm='FR' if j['control'] else 'HStem',variant=j.get('variant',semantic(j['config'])),mode=j['mode'],task=task,rx=int(rx),
                        accuracy_pct=100*float((y==pr).mean()),macro_f1_pct=100*f1_score(y,pr,average='macro',zero_division=0),packets=len(y),
                        confusion_json=json.dumps(confusion_matrix(y,pr,labels=np.arange(logits.shape[1])).tolist())))
            del m;torch.cuda.empty_cache()
    write_csv(folder/'RX_METRICS.csv',rows)
    write(marker,dict(status='COMPLETE',all_fit_seal_sha256=digest(seal),files_sha256={f.name:digest(f) for f in folder.iterdir() if f.suffix in ('.npz','.csv')}))


def costs(phase,jobs):
    from results_s59 import count_macs
    path=OUT/phase/'INFERENCE.csv'
    if path.exists():return
    rows=[]
    for variant in sorted({j.get('variant',j['id']) for j in jobs}):
        j=next(j for j in jobs if j.get('variant',j['id'])==variant)
        raw=data.source(j['dataset'],j['fold'],j['seed_label']);x=torch.from_numpy(np.ascontiguousarray(raw['validation']['x'][:128])).cuda();del raw
        setup(j['seed']);m=cm.build(j['config'],j['seed'],j['dataset'],j['control']).cuda().eval()
        m.load_state_dict(torch.load(RUNS/j['id']/'model.pt',map_location='cpu',weights_only=True));mac=count_macs(m,x)
        for batch in (1,128):
            times=[]
            with torch.inference_mode():
                for _ in range(10):m(x[:batch])
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                for _ in range(40):
                    torch.cuda.synchronize();t=time.perf_counter();m(x[:batch]);torch.cuda.synchronize();times.append(1000*(time.perf_counter()-t))
            rows.append(dict(variant=variant,mode=j['mode'],batch=batch,parameters=sum(p.numel() for p in m.parameters()),counted_MAC=mac['counted_total_macs'],
                p50_batch_ms=float(np.percentile(times,50)),p95_batch_ms=float(np.percentile(times,95)),throughput_packets_per_second=1000*batch/float(np.mean(times)),
                peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20))
        del m,x;torch.cuda.empty_cache()
    write_csv(path,rows)
