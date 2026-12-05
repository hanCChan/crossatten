"""Fixed-parameter, source-only BN batch-composition intervention; zero fitting."""
from pathlib import Path
import sys,json,inspect,copy,subprocess
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'research/s56_shen_w0'))
import train_s56 as base
import s56_common as old
import data_s56 as data
from s56_common import torch,np,F,read,write,write_csv,digest,array_sha,cpu_state,build,setup,make_ema,calibrated_ema_candidate,now,atomic_torch
import pandas as pd
from torch.optim.swa_utils import update_bn

EXEC=Path('D:/crossatten/.execution-s57')
PUB=HERE/'evidence'
OUT=HERE/'results'
REG=PUB/'S57_REGISTRATION.json'
SEAL=PUB/'S57_CALIBRATION_SEAL.json'
MODELS=EXEC/'models'

def event(**values):
    EXEC.mkdir(parents=True,exist_ok=True)
    with (EXEC/'ACCESS.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(time=now(),**values))+'\n')

def parameter_hash(model):
    h=old.sha256()
    for k,v in model.named_parameters():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def batch_rows(dataset,fold,seed,variant,rx,y):
    records=[]
    for i,start in enumerate(range(0,len(y),128)):
        r=np.asarray(rx[start:start+128]);t=np.asarray(y[start:start+128]);n=len(t)
        groups=np.unique(r*100+t,return_counts=True)[1]
        records.append(dict(dataset=dataset,fold=fold,seed=seed,variant=variant,batch=i,packets=n,
            unique_rx=len(np.unique(r)),unique_tx=len(np.unique(t)),unique_rx_tx=len(groups),
            largest_rx_tx_fraction=float(groups.max()/n),pure_rx_tx=bool(len(groups)==1)))
    return records

def register():
    if REG.exists():raise FileExistsError('Preserve preregistration')
    PUB.mkdir(parents=True,exist_ok=True);EXEC.mkdir(parents=True,exist_ok=True)
    plan=base.verified_seal();jobs=[]
    for job in plan['jobs']:
        folder=old.RUNS/job['id'];result=read(folder/'result.json')
        assert result['selected_epoch']==40
        snapshot=torch.load(folder/'resume.pt',map_location='cpu',weights_only=True)
        assert len(snapshot['history'])==40 and snapshot['best_epoch']==40 and int(snapshot['shadow']['n_averaged'])==2520
        baseline=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
        assert all(torch.equal(v,snapshot['best'][k]) for k,v in baseline.items())
        jobs.append(dict(**job,resume_path=str(folder/'resume.pt'),resume_sha256=digest(folder/'resume.pt'),
            baseline_path=str(folder/'model.pt'),baseline_sha256=digest(folder/'model.pt'),history_sha256=digest(folder/'history.csv')))
    source=inspect.getsource(update_bn)
    (PUB/'TORCH_UPDATE_BN_INSTALLED.txt').write_text('PyTorch '+str(torch.__version__)+'; source: torch.optim.swa_utils.update_bn\n'+source,encoding='utf-8')
    paths={Path(p) for p in plan['code_sha256']};paths.update(HERE.glob('*.py'))
    instruction=Path('C:/Users/HanChengcheng/.codex/attachments/3af1596f-de4d-4899-ab5b-41042c6baa0b/已粘贴的文本.txt')
    write(REG,dict(status='FROZEN_AUTHORIZED',registered_at=now(),base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        authority='Author-supplied BN-order diagnostic plan, 2026-12-05',instruction_sha256=digest(instruction),
        jobs=jobs,permutation_seed=56056,calibration_batch=128,calibration_packets=8000,
        new_training_runs=0,optimizer_updates=0,epoch_selection='fixed original selected epoch40 for all6; no new selection',
        allowed_new_Dev_models='only six fixed-shuffle calibrated EMA models, sealed together before evaluation',
        source_only_extra_statistics=['Student_end40','EMA_uncalibrated_end40','B_ordered','B_shuffle'],
        gap_recovery_majority_threshold=.5,conditional_bootstrap=dict(unit='RX averaged over three fixed seeds',draws=10000,seed=57057),
        historical_plan_sha256=digest(base.REG),historical_fit_seal_sha256=digest(base.SEAL),
        historical_evaluation_seal_sha256=digest(base.OUT/'S56_EVALUATION_SEAL.json'),
        protocol_sha256=digest(HERE/'S57_PROTOCOL.zh-CN.md'),installed_torch=str(torch.__version__),
        update_bn_file_sha256=digest(inspect.getfile(update_bn)),update_bn_source_sha256=digest(PUB/'TORCH_UPDATE_BN_INSTALLED.txt'),
        code_sha256={str(p.resolve()):digest(p) for p in sorted(paths)},
        protected_and_Confirm_IQ_access=False,manuscript_modified=False))
    print('S57 registered 6 fixed-shuffle BN interventions; new fits/updates = 0',flush=True)

def verified_plan():
    plan=read(REG);assert plan['status']=='FROZEN_AUTHORIZED' and len(plan['jobs'])==6
    base.verified_seal()
    assert digest(base.REG)==plan['historical_plan_sha256'] and digest(base.SEAL)==plan['historical_fit_seal_sha256']
    assert digest(base.OUT/'S56_EVALUATION_SEAL.json')==plan['historical_evaluation_seal_sha256']
    assert digest(HERE/'S57_PROTOCOL.zh-CN.md')==plan['protocol_sha256']
    for p,h in plan['code_sha256'].items():assert digest(p)==h,p
    for job in plan['jobs']:
        assert digest(job['resume_path'])==job['resume_sha256'] and digest(job['baseline_path'])==job['baseline_sha256']
    return plan

def source_data(fold):
    freeze=read(data.FREEZE);split=freeze['splits'][str(fold)];assert digest(split['path'])==split['sha256']
    parts=[]
    for rx in split['source_rx']:
        folder=data.check_role(fold,rx,'fit')
        for name,h in freeze['cells'][rx]['files_sha256'].items():assert digest(folder/name)==h
        part={k:np.load(folder/(k+'.npy'),mmap_mode='r',allow_pickle=False) for k in ('x','y','rows')}
        part['ids']=data.RX.index(rx)*2000+np.arange(2000,dtype=np.int64);parts.append(part)
        event(role='source_fit_and_validation',fold=fold,rx=rx,packets=2000)
    pool={k:np.concatenate([p[k] for p in parts]) for k in ('x','y','rows','ids')}
    pool['rx']=np.concatenate([np.full(2000,i,dtype=np.int64) for i in range(5)])
    positions={int(identity):i for i,identity in enumerate(pool['ids'])}
    with np.load(split['path'],allow_pickle=False) as f:
        result={role:{k:v[[positions[int(i)] for i in f[role]]] for k,v in pool.items()} for role in ('train','validation')}
    assert len(result['train']['y'])==8000 and len(result['validation']['y'])==2000
    return result

def permit_target(fold,rx):
    if not SEAL.exists():raise PermissionError('All six S57 calibrated models must be sealed')
    return data.check_role(fold,rx,'target',seal_checked=True)

def targets(fold):
    parts=[];freeze=read(data.FREEZE)
    for rx in data.PROTOCOL['folds'][fold]['dev_val']:
        folder=permit_target(fold,rx)
        for name,h in freeze['cells'][rx]['files_sha256'].items():assert digest(folder/name)==h
        item={k:np.load(folder/(k+'.npy'),mmap_mode='r',allow_pickle=False) for k in ('x','y','rows')}
        item['ids']=data.RX.index(rx)*2000+np.arange(2000,dtype=np.int64)
        item['rx']=np.full(2000,data.RX.index(rx),dtype=np.int64);parts.append(item)
        event(role='Dev_report_only',fold=fold,rx=rx,packets=2000)
    return {k:np.concatenate([p[k] for p in parts]) for k in ('x','y','rows','ids','rx')}

def metrics(y,pred):
    cm=np.bincount(y*10+pred,minlength=100).reshape(10,10)
    den=cm.sum(0)+cm.sum(1)
    return dict(accuracy_pct=100*float(cm.trace()/cm.sum()),macro_f1_pct=100*float(np.divide(2*cm.diagonal(),den,out=np.zeros(10),where=den>0).mean())),cm

def composition_audit():
    records=[]
    ledger=pd.read_csv(old.PUB/'S56_PACKET_LEDGER.csv').set_index('packet_id')
    frozen=read(data.FREEZE)
    for fold in (0,1):
        with np.load(frozen['splits'][str(fold)]['path'],allow_pickle=False) as f:ids=f['train']
        meta=ledger.loc[ids];r=meta.rx.map(data.RX.index).to_numpy();y=meta.label.to_numpy()
        records.extend(batch_rows('Shen',fold,0,'ordered',r,y))
        generator=torch.Generator(device='cuda').manual_seed(56056)
        perm=torch.randperm(len(ids),generator=generator,device='cuda').cpu().numpy()
        records.extend(batch_rows('Shen',fold,0,'fixed_shuffle',r[perm],y[perm]))
    s55=ROOT/'research/s55_wisig_hstem/evidence';frozen=read(s55/'S55_DATA_FREEZE.json')
    for dataset in ('ManyRx','ManySig'):
        ledger=pd.read_csv(s55/f'S55_{dataset}_PACKETS.csv').set_index('packet_id')
        for key,part in frozen['splits'].items():
            if not key.startswith(dataset+'_'):continue
            assert digest(part['path'])==part['sha256']
            with np.load(part['path'],allow_pickle=False) as f:meta=ledger.loc[f['train']]
            fold=int(key.split('_f')[1].split('_')[0]);seed=int(key.split('_s')[1])
            records.extend(batch_rows(dataset,fold,seed,'S55_original_random_split_order',meta.rx_index.to_numpy(),meta.label.to_numpy()))
    frame=pd.DataFrame(records);frame.to_csv(OUT/'S57_BATCH_COMPOSITION.csv',index=False)
    summaries=[]
    for (d,f,s,v),g in frame.groupby(['dataset','fold','seed','variant']):
        summaries.append(dict(dataset=d,fold=int(f),seed=int(s),variant=v,batches=len(g),pure_batches=int(g.pure_rx_tx.sum()),
            pure_batch_fraction=float(g.pure_rx_tx.mean()),dominant_at_least_75pct_fraction=float((g.largest_rx_tx_fraction>=.75).mean()),
            average_unique_rx=float(g.unique_rx.mean()),average_unique_tx=float(g.unique_tx.mean()),
            mean_largest_rx_tx_fraction=float(g.largest_rx_tx_fraction.mean())))
    write_csv(OUT/'S57_BATCH_SUMMARY.csv',summaries)

def calibrate():
    plan=verified_plan();OUT.mkdir(exist_ok=True);MODELS.mkdir(parents=True,exist_ok=True)
    assert not SEAL.exists(),'Calibration already complete'
    try:permit_target(0,data.PROTOCOL['folds'][0]['dev_val'][0])
    except PermissionError:pass
    else:raise AssertionError('S57 target gate open before derived seal')
    composition_audit();records=[];source_rows=[];bnrows=[];historyrows=[]
    key=None;raw=None;gpu=None
    for job in plan['jobs']:
        if key!=job['fold']:
            del raw,gpu;torch.cuda.empty_cache();raw=source_data(job['fold'])
            gpu={role:{k:torch.from_numpy(np.ascontiguousarray(part[k])).cuda() for k in ('x','y','rx')} for role,part in raw.items()};key=job['fold']
        setup(job['data_seed']);snapshot=torch.load(job['resume_path'],map_location='cpu',weights_only=True)
        assert snapshot['best_epoch']==40 and len(snapshot['history'])==40
        student=build(job['data_seed']).cuda();student.load_state_dict(snapshot['model']);student.eval()
        shadow=make_ema(student);shadow.load_state_dict(snapshot['shadow']);shadow.eval()
        original=build(job['data_seed']).cuda().eval();original.load_state_dict(torch.load(job['baseline_path'],map_location='cpu',weights_only=True))
        shadow_before=cpu_state(shadow);student_before=cpu_state(student);params=parameter_hash(shadow.module)
        order=torch.Generator(device='cuda').manual_seed(job['data_seed'])
        old.restore_rng(snapshot['rng'],order)
        ordered,proof1=calibrated_ema_candidate(shadow,gpu['train']['x'].split(128),role='fit_train')
        replay=cpu_state(ordered);oldstate=cpu_state(original)
        if not all(torch.equal(v,oldstate[k]) for k,v in replay.items()):
            diff={k:float((v-oldstate[k]).abs().max()) for k,v in replay.items() if not torch.equal(v,oldstate[k])}
            write(OUT/'S57_ORDERED_REPLAY_FAILURE.json',dict(job=job['id'],differences=diff))
            raise ValueError('Ordered BN replay must reproduce original B exactly before the intervention')
        old.restore_rng(snapshot['rng'],order)
        generator=torch.Generator(device='cuda').manual_seed(plan['permutation_seed'])
        perm=torch.randperm(8000,generator=generator,device='cuda')
        candidate,proof2=calibrated_ema_candidate(shadow,(gpu['train']['x'][indices] for indices in perm.split(128)),role='fit_train')
        assert proof1['samples']==proof2['samples']==8000 and proof1['batches']==proof2['batches']==63
        assert parameter_hash(candidate)==params==parameter_hash(original)
        assert all(torch.equal(v,shadow_before[k]) for k,v in cpu_state(shadow).items())
        assert all(torch.equal(v,student_before[k]) for k,v in cpu_state(student).items())
        allowed=set()
        for name,module in candidate.named_modules():
            if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):
                allowed.update(name+'.'+suffix for suffix in ('running_mean','running_var','num_batches_tracked'))
                a=original.get_submodule(name)
                for channel in range(len(module.running_var)):
                    bnrows.append(dict(fold=job['fold'],seed=job['seed'],layer=name,channel=channel,
                        ordered_mean=float(a.running_mean[channel]),shuffled_mean=float(module.running_mean[channel]),
                        ordered_variance=float(a.running_var[channel]),shuffled_variance=float(module.running_var[channel]),
                        variance_ratio=float(module.running_var[channel]/a.running_var[channel])))
        newstate=cpu_state(candidate);changed=[k for k,v in newstate.items() if not torch.equal(v,oldstate[k])]
        assert set(changed)<=allowed and changed
        folder=MODELS/job['id'];folder.mkdir(exist_ok=True)
        atomic_torch(folder/'model.pt',newstate)
        np.savez(folder/'calibration_order.npz',permutation=perm.cpu().numpy(),packet_ids=raw['train']['ids'][perm.cpu().numpy()])
        for variant,model in (('Student_end40',student),('EMA_uncalibrated_end40',shadow.module),('B_ordered',original),('B_shuffle',candidate)):
            logits=base.predict(model,gpu['validation']['x']);ce=base.rx_ce(logits,gpu['validation']['y'],gpu['validation']['rx'])
            labels=logits.argmax(1).cpu().numpy();m,cm=metrics(raw['validation']['y'],labels)
            if variant=='Student_end40':assert abs(ce-snapshot['history'][-1]['raw_source_rx_equal_ce'])<1e-6
            if variant=='B_ordered':assert abs(ce-snapshot['best_ce'])<1e-6
            source_rows.append(dict(fold=job['fold'],seed=job['seed'],variant=variant,source_RX_equal_CE=ce,**m))
            np.savez_compressed(folder/(variant+'_source.npz'),logits=logits.cpu().numpy(),y=raw['validation']['y'],pred=labels,
                ids=raw['validation']['ids'],raw_row=raw['validation']['rows'],confusion=cm)
        for row in snapshot['history']:historyrows.append(dict(fold=job['fold'],seed=job['seed'],**row))
        record=dict(job_id=job['id'],fold=job['fold'],seed=job['seed'],registration_sha256=digest(REG),
            original_resume_sha256=job['resume_sha256'],model_sha256=digest(folder/'model.pt'),parameters_sha256=params,
            calibration_order_sha256=digest(folder/'calibration_order.npz'),permutation_seed=56056,
            only_BN_buffers_changed=True,changed_state_keys=changed,ordered_replay_all_tensors_exact=True,
            student_and_shadow_preserved=True,optimizer_updates=0,selected_epoch=40,
            source_predictions_sha256={p.name:digest(p) for p in folder.glob('*_source.npz')})
        write(folder/'record.json',record);records.append(record)
        print('S57 calibrated and source-verified',job['id'],flush=True)
        del student,shadow,original,ordered,candidate,snapshot,logits;torch.cuda.empty_cache()
    write_csv(OUT/'S57_SOURCE_METRICS.csv',source_rows);write_csv(OUT/'S57_BN_CHANNELS.csv',bnrows)
    write_csv(OUT/'S57_ORIGINAL_HISTORY.csv',historyrows)
    write(SEAL,dict(status='ALL_SIX_CALIBRATED',registration_sha256=digest(REG),records=records,finished_at=now(),new_training_runs=0,optimizer_updates=0))
    print('S57 all6 fixed BN variants sealed; Dev report-only gate opened',flush=True)

def verified_calibration():
    plan=verified_plan();seal=read(SEAL)
    assert seal['status']=='ALL_SIX_CALIBRATED' and seal['registration_sha256']==digest(REG) and len(seal['records'])==6
    assert {r['job_id'] for r in seal['records']}=={j['id'] for j in plan['jobs']}
    for r in seal['records']:
        folder=MODELS/r['job_id']
        assert digest(folder/'model.pt')==r['model_sha256'] and read(folder/'record.json')==r
        assert digest(folder/'calibration_order.npz')==r['calibration_order_sha256']
        for name,h in r['source_predictions_sha256'].items():assert digest(folder/name)==h
    return plan

def evaluate():
    plan=verified_calibration();sealpath=OUT/'S57_EVALUATION_SEAL.json'
    if sealpath.exists():raise FileExistsError('Preserve final S57 predictions')
    predictions=[];folder=EXEC/'predictions';folder.mkdir(exist_ok=True)
    for job in plan['jobs']:
        setup(job['data_seed']);model=build(job['data_seed']).cuda().eval()
        model.load_state_dict(torch.load(MODELS/job['id']/'model.pt',map_location='cpu',weights_only=True))
        raw=targets(job['fold'])
        with torch.inference_mode():
            logits=torch.cat([model(torch.from_numpy(np.ascontiguousarray(x)).cuda()).cpu() for x in np.array_split(raw['x'],int(np.ceil(len(raw['y'])/128)))]).numpy()
        path=folder/(job['id']+'_Dev.npz')
        np.savez_compressed(path,logits=logits,pred=logits.argmax(1),y=raw['y'],ids=raw['ids'],rx=raw['rx'],raw_row=raw['rows'])
        predictions.append(dict(variant='B_shuffle',fold=job['fold'],seed=job['seed'],path=str(path),sha256=digest(path)))
        print('S57 Dev',job['id'],round(100*float((logits.argmax(1)==raw['y']).mean()),4),flush=True)
        del model,raw;torch.cuda.empty_cache()
    write(sealpath,dict(status='COMPLETE',registration_sha256=digest(REG),calibration_seal_sha256=digest(SEAL),predictions=predictions,completed_at=now()))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('register','calibrate','evaluate'));args=p.parse_args()
    {'register':register,'calibrate':calibrate,'evaluate':evaluate}[args.mode]()
