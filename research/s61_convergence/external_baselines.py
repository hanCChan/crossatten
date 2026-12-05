"""Preserve successful native baselines; repair whole failed cohorts using source data only."""
from c61_common import *
import core_models as cm
from core_models import torch,np,F,setup,cpu_state,rng_state,restore_rng
import engine as e,sys,time,math
import cohort_data as data
sys.path.insert(0,str(ROOT/'research/s53_shen_tifs2022'))
import baseline_models as b
from statistics import mean


class External(torch.nn.Module):
    def __init__(self,method,seed):
        super().__init__();self.method=method;self.native=b.build(method,seed)
    def forward(self,x):return b.forward(self.native,self.method,x)[0]


def loss(model,j,x,y,noise,channel):
    if j['method']==b.MA:
        logits,z=model.native(b.spectrum(b.pair_views(channel,x,noise)))
        return b.pair_loss(logits,z,y.repeat(2))
    if j['method']=='Shen-CIS-CE':
        from xa.frontends import awgn
        x=awgn(x,0,49,noise)
    return F.cross_entropy(model(x),y)


def train_one(j,arrays,registration,diagnostic=False):
    folder=RUNS/j['id'];folder.mkdir(parents=True,exist_ok=True)
    def verify():
        r=read(folder/'result.json');assert r['job']==j and r['registration_sha256']==digest(registration)
        for f,h in r['sealed_sha256'].items():assert digest(folder/f)==h
        return r
    if (folder/'result.json').exists():return verify()
    setup(j['seed']);m=External(j['method'],j['seed']).cuda()
    opt=(torch.optim.SGD(m.parameters(),lr=j['lr'],momentum=.9) if j['method']=='Shen-CIS-CE' else torch.optim.Adam(m.parameters(),lr=j['lr']))
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.5 if j['method']==b.MA else .2 if j['method']=='Shen-CIS-CE' else .1,
        patience=9 if j['method'] in (b.MA,'Shen-CIS-CE') else 5,min_lr=1e-6,threshold=0.)
    order=cm.s.generator(j['seed']);noise=cm.s.generator(j['seed']+1);channel=b.Channel('cuda')
    cfg=dict(job=j,registration_sha256=digest(registration),source_selection='clean source CE, before target; native augmentation/objective retained',diagnostic=diagnostic)
    history=[];best=None;best_ce=float('inf');best_epoch=0;resume=folder/'resume.pt'
    if resume.exists():
        snap=torch.load(resume,map_location='cpu',weights_only=True);assert snap['config']==cfg
        m.load_state_dict(snap['model']);opt.load_state_dict(snap['optimizer']);scheduler.load_state_dict(snap['scheduler'])
        restore_rng(snap['rng'],order);noise.set_state(snap['noise']);history,best,best_ce,best_epoch=[snap[k] for k in ('history','best','best_ce','best_epoch')];del snap
    else:write(folder/'config.json',cfg)
    tr,va=arrays['train'],arrays['validation'];steps=math.ceil(len(tr['y'])/j['batch'])
    for ep in range(len(history)+1,j['epochs']+1):
        if not diagnostic and ep>max(40,j['minimum_epochs']) and ep-1-best_epoch>=j['patience']:break
        t=time.perf_counter();m.train();total=torch.zeros((),device='cuda')
        for ids in torch.randperm(len(tr['y']),device='cuda',generator=order).split(j['batch']):
            objective=loss(m,j,tr['x'][ids],tr['y'][ids],noise,channel);assert torch.isfinite(objective)
            opt.zero_grad(set_to_none=True);objective.backward();opt.step();total+=objective.detach()*len(ids)
        scores=e.predict(m,va['x']);ce=e.rx_ce(scores,va['y'],va['rx']);assert math.isfinite(ce)
        if ce<best_ce:best,best_ce,best_epoch=cpu_state(m),ce,ep
        if ep>30:scheduler.step(ce)
        history.append(dict(epoch=ep,updates=ep*steps,training_objective=float(total/len(tr['y'])),source_CE=ce,
            source_accuracy_pct=100*float((scores.argmax(1)==va['y']).float().mean()),
            dominant_class_fraction=float(torch.bincount(scores.argmax(1),minlength=10).max()/len(va['y'])),
            network_input_views=len(tr['y'])*(2 if j['method']==b.MA else 1),original_packet_exposures=len(tr['y']),
            epoch_wall_seconds=time.perf_counter()-t,learning_rate=opt.param_groups[0]['lr']))
        atomic_torch(resume,dict(config=cfg,model=cpu_state(m),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),rng=rng_state(order),noise=noise.get_state(),
            history=history,best=best,best_ce=best_ce,best_epoch=best_epoch))
        write_csv(folder/'history.csv',history)
        if ep==1 or ep%10==0:print(now(),j['id'],ep,round(ce,5),flush=True)
    atomic_torch(folder/'model.pt',best);chosen=history[best_epoch-1]
    write(folder/'result.json',dict(status='COMPLETE',job=j,registration_sha256=digest(registration),epochs_completed=len(history),selected_epoch=best_epoch,
        source_CE=best_ce,source_accuracy_pct=chosen['source_accuracy_pct'],source_learning_verified=chosen['source_accuracy_pct']>15 and chosen['dominant_class_fraction']<.95,
        diagnostic_only=diagnostic,updates=steps*len(history),network_input_views=sum(r['network_input_views'] for r in history),
        sealed_sha256={f:digest(folder/f) for f in ('model.pt','history.csv','config.json')}))
    return verify()


def unit(method,dataset,label):
    seed=label
    if dataset.startswith('Fed_'):
        import s59
        seed=next(j['seed'] for j in read(s59.REG)['jobs'] if j['direction']==dataset[4:] and j['seed_label']==label)
    return dict(method=method,dataset=dataset,fold=0,seed_label=label,seed=seed,batch=32 if method==b.MA else 64 if method=='Shen-CIS-CE' else 128,
        patience=30 if method==b.MA else 20,minimum_epochs=80 if method=='WaveMLP-adapted' else 40,
        epochs=160 if method==b.MA else 500 if method=='Shen-CIS-CE' else 200)


def run():
    policy_path=PUB/'EXTERNAL_SOURCE_GRID.json'
    grids={b.MA:[.0003,.0001],'Shen-CIS-CE':[.001,.01],'WaveMLP-adapted':[.001,.0003]}
    specs=[('TIFS22',m,[('TIFS22',k) for k in (5101,5102,5103)]) for m in grids]
    specs.append(('Federated','WaveMLP-adapted',[(f'Fed_{d}',201) for d in ('N210_to_RTL','RTL_to_N210')]))
    policy=dict(status='FROZEN_SOURCE_ONLY_GRID',specs=specs,grids=grids,epochs=40,
        selection='all fixed seeds/directions pass source learning gate, then minimum mean normalized source CE; one recipe per method and dataset protocol',
        native_architectures_reused=True,no_target_access=True,parent_registration_sha256=digest(REG),
        code_sha256={str(f):digest(f) for f in sorted(HERE.glob('*.py'))})
    # JSON round-trip normalizes tuple/list representation for idempotent comparison.
    immutable(policy_path,json.loads(json.dumps(policy)))
    decisions=[];jobs=[]
    for group,method,units in specs:
        candidates=[]
        for lr in grids[method]:
            results=[]
            for dataset,label in units:
                j=unit(method,dataset,label);j.update(id=f'Xsource_{group}_{method}_{dataset}_s{label}_lr{lr:g}',lr=lr,epochs=40)
                arrays=e.gpu(data.source(dataset,0,label));results.append(train_one(j,arrays,policy_path,diagnostic=True));del arrays;torch.cuda.empty_cache()
            candidates.append(dict(lr=lr,mean_source_CE=mean(r['source_CE'] for r in results),all_source_learning=all(r['source_learning_verified'] for r in results),results=results))
        eligible=[c for c in candidates if c['all_source_learning']]
        if not eligible:
            decisions.append(dict(group=group,method=method,status='SOURCE_REVIEW_REQUIRED',candidates=candidates));continue
        chosen=min(eligible,key=lambda c:(c['mean_source_CE'],c['lr']))
        decisions.append(dict(group=group,method=method,status='SOURCE_SELECTED',chosen_lr=chosen['lr'],candidates=candidates))
        final_units=units if group=='TIFS22' else [(f'Fed_{d}',k) for d in ('N210_to_RTL','RTL_to_N210') for k in (201,202,203)]
        for dataset,label in final_units:
            j=unit(method,dataset,label);j.update(id=f'Xfinal_{dataset}_{method}_s{label}',lr=chosen['lr']);jobs.append(j)
    decision_path=PUB/'EXTERNAL_SOURCE_DECISION.json';immutable(decision_path,dict(decisions=decisions,source_grid_sha256=digest(policy_path),no_target_selection=True))
    phase=PUB/'EXTERNAL_REGISTRATION.json';immutable(phase,dict(status='FROZEN_AUTHORIZED',jobs=jobs,source_decision_sha256=digest(decision_path)))
    for j in jobs:
        arrays=e.gpu(data.source(j['dataset'],0,j['seed_label']));train_one(j,arrays,phase);del arrays;torch.cuda.empty_cache()
    seal=PUB/'EXTERNAL_ALL_FITS_SEAL.json'
    immutable(seal,dict(status='ALL_COMPLETE',registration_sha256=digest(phase),fits=[read(RUNS/j['id']/'result.json') for j in jobs]))
    evaluate(jobs,seal);costs(jobs)


def evaluate(jobs,seal):
    from sklearn.metrics import f1_score
    folder=OUT/'EXTERNAL';folder.mkdir(parents=True,exist_ok=True);marker=folder/'EVALUATION_SEAL.json'
    if marker.exists():
        for file,h in read(marker)['files_sha256'].items():assert digest(folder/file)==h
        return
    rows=[]
    for dataset in sorted({j['dataset'] for j in jobs}):
        raw=data.target(dataset,0,seal)
        for j in [j for j in jobs if j['dataset']==dataset]:
            result=read(RUNS/j['id']/'result.json');setup(j['seed']);m=External(j['method'],j['seed']).cuda()
            m.load_state_dict(torch.load(RUNS/j['id']/'model.pt',map_location='cpu',weights_only=True))
            for task,p in raw.items():
                logits=np.concatenate([e.predict(m,torch.from_numpy(np.ascontiguousarray(x)).cuda()).cpu().numpy() for x in np.array_split(p['x'],math.ceil(len(p['y'])/128))])
                pred=logits.argmax(1);np.savez_compressed(folder/(j['id']+'_'+task+'.npz'),logits=logits,pred=pred,y=p['y'],ids=p['ids'])
                rows.append(dict(dataset=dataset,method=j['method'],seed=j['seed_label'],task=task,
                    accuracy_pct=100*float((pred==p['y']).mean()),macro_f1_pct=100*f1_score(p['y'],pred,average='macro',zero_division=0),
                    source_accuracy_pct=result['source_accuracy_pct'],source_learning_verified=result['source_learning_verified']))
            del m;torch.cuda.empty_cache()
        del raw
    if rows:write_csv(folder/'METRICS.csv',rows)
    write(marker,dict(status='COMPLETE' if rows else 'NO_SOURCE_QUALIFIED_METHOD',all_fit_seal_sha256=digest(seal),
        files_sha256={f.name:digest(f) for f in folder.iterdir() if f.suffix in ('.npz','.csv')}))


def costs(jobs):
    folder=OUT/'EXTERNAL';path=folder/'INFERENCE.csv'
    if path.exists():return
    from results_s59 import count_macs
    records=[]
    for dataset,method in sorted({(j['dataset'],j['method']) for j in jobs}):
        j=next(j for j in jobs if (j['dataset'],j['method'])==(dataset,method));raw=data.source(dataset,0,j['seed_label'])
        x=torch.from_numpy(np.ascontiguousarray(raw['validation']['x'][:128])).cuda();del raw
        setup(j['seed']);m=External(method,j['seed']).cuda().eval();m.load_state_dict(torch.load(RUNS/j['id']/'model.pt',map_location='cpu',weights_only=True))
        mac=count_macs(m,x)
        for batch in (1,128):
            ms=[]
            with torch.inference_mode():
                for _ in range(10):m(x[:batch])
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                for _ in range(40):
                    torch.cuda.synchronize();t=time.perf_counter();m(x[:batch]);torch.cuda.synchronize();ms.append(1000*(time.perf_counter()-t))
            records.append(dict(dataset=dataset,method=method,batch=batch,parameters=sum(p.numel() for p in m.parameters()),counted_MAC=mac['counted_total_macs'],
                p50_batch_ms=float(np.percentile(ms,50)),p95_batch_ms=float(np.percentile(ms,95)),packets_per_second=1000*batch/mean(ms),peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20))
        del m,x;torch.cuda.empty_cache()
    if records:write_csv(path,records)


if __name__=='__main__':run()
