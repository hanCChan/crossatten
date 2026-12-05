"""Source-only data adapters; new target access requires a new full-cohort seal."""
from c61_common import *
import sys,numpy as np
sys.path.insert(0,str(ROOT/'research/s58_shen_a2'))
import s58
sys.path.insert(0,str(ROOT/'research/s55_wisig_hstem'))
import data_s55 as wifi
sys.path.insert(0,str(ROOT/'research/s59_cross_hardware'))
import s59


def source(dataset,fold,seed):
    if dataset=='TMC':return s58.source_data(fold)
    if dataset=='TIFS22':
        freeze=read(ROOT/'research/s53_shen_tifs2022/evidence/S53_DATA_FREEZE.json');result={}
        for role in ('train','validation'):
            item=freeze['arrays'][role];assert digest(item['path'])==item['sha256']
            with np.load(item['path'],allow_pickle=False) as p:
                result[role]={k:p[k].copy() for k in ('x','y')}
            result[role]['rx']=np.zeros(len(result[role]['y']),dtype=np.int64)
            result[role]['ids']=np.arange(len(result[role]['y']),dtype=np.int64)+(0 if role=='train' else 100000)
        event(dataset=dataset,role='source',seed=seed);return result
    if dataset.startswith('Fed_'):
        direction=dataset[4:];freeze=read(s59.FREEZE);rx=s59.DIRECTIONS[direction][0];result={}
        for role,item in freeze['arrays'][rx].items():
            result[role]={}
            for key in ('x','y','rows'):
                f=item['arrays'][key];assert digest(f['path'])==f['sha256'];result[role][key]=np.load(f['path'],allow_pickle=False)
            result[role]['rx']=np.zeros(len(result[role]['y']),dtype=np.int64);result[role]['ids']=result[role]['rows']
        event(dataset=dataset,role='source',seed=seed);return result
    if dataset not in ('ManyRx','ManySig'):raise PermissionError('Unregistered dataset')
    plan=read(PUB/'WISIG_ALIGNED_SPLITS.json');assert plan['status']=='EXACT_HISTORICAL_SOURCE_INDICES_VERIFIED'
    assert digest(wifi.FREEZE)==plan['S55_freeze_sha256']
    part=next(r for r in plan['splits'] if (r['dataset'],r['fold'],r['seed'])==(dataset,fold,seed))
    blocks=[wifi.cell(dataset,rx,day,'fit',fold) for rx in part['source_rx'] for day in (1,2)]
    pool={k:np.concatenate([b[k] for b in blocks]) for k in ('x','y','ids','rx','day')};pos={int(v):i for i,v in enumerate(pool['ids'])}
    result={}
    for role,key in [('train','train_packet_ids'),('validation','validation_packet_ids')]:
        ids=np.asarray([pos[int(v)] for v in part[key]],dtype=np.int64);result[role]={k:v[ids] for k,v in pool.items()}
    event(dataset=dataset,fold=fold,seed=seed,role='aligned_legacy_source');return result


def target(dataset,fold,seal):
    if not seal or read(seal).get('status')!='ALL_COMPLETE':raise PermissionError('New cohort is not sealed')
    event(dataset=dataset,fold=fold,role='historical_target_after_new_all_fit_seal',seal_sha256=digest(seal))
    if dataset=='TMC':return {'Dev':s58.target_data(fold)}
    if dataset=='TIFS22':
        freeze=read(ROOT/'research/s53_shen_tifs2022/evidence/S53_DATA_FREEZE.json');result={}
        for key,item in freeze['arrays'].items():
            if key in ('train','validation'):continue
            assert digest(item['path'])==item['sha256']
            with np.load(item['path'],allow_pickle=False) as p:r={k:p[k].copy() for k in ('x','y')}
            r['rx']=np.zeros(len(r['y']),dtype=np.int64);r['ids']=np.arange(len(r['y']),dtype=np.int64);result[key]=r
        return result
    if dataset.startswith('Fed_'):
        # s59 additionally checks its original all24 seal and packet hashes.
        p=s59.target(dataset[4:]);return {'CR':dict(x=p['x'].cpu().numpy(),y=p['y'],rx=np.zeros(len(p['y']),dtype=np.int64),ids=p['rows'])}
    if dataset not in ('ManyRx','ManySig'):raise PermissionError('Confirm/protected or unknown data never allowed')
    result={};freeze=read(wifi.FREEZE);part=freeze['splits'][f'{dataset}_f{fold}_s7101']
    for task,days in [('CR',(1,2)),('CRD',(3,4))]:
        cells=[wifi.cell(dataset,rx,day,'target',fold,seal_checked=True) for rx in part['target_rx'] for day in days]
        result[task]={k:np.concatenate([v[k] for v in cells]) for k in ('x','y','ids','rx','day')}
    return result
