"""Canonical w0 compact-cache audit and fold/seed-specific source roles."""
from s55_common import *
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
import sys
sys.path.insert(0,str(ROOT/'lib'))
from xa.wisig import RX,receivers,power_normalize

RAW=Path('D:/crossatten/stage_1/data/wisig')
FREEZE=PUB/'S55_DATA_FREEZE.json'

def prepare():
    PUB.mkdir(parents=True,exist_ok=True);EXEC.mkdir(parents=True,exist_ok=True)
    if FREEZE.exists():
        print('S55 data freeze already exists; no cache overwrite',flush=True);return
    cells=[];datasets={};ledgers={}
    for dataset in ('ManyRx','ManySig'):
        source=RAW/(dataset+'.pkl')
        old=read(ROOT/f'05-wisig/out/05-1-{dataset}-manifest.json')
        checksum=digest(source)
        if checksum!=old['source_sha256']:raise ValueError('Official compact source checksum differs')
        print('S55 verified compact archive',dataset,flush=True)
        with source.open('rb') as f:d=pickle.load(f)
        assert d['equalized_list']==[0,1] and len(d['tx_list'])==(10 if dataset=='ManyRx' else 6)
        assert d['max_sig']==(200 if dataset=='ManyRx' else 1000)
        dates=sorted(d['capture_date_list']);assert dates==old['capture_dates']
        ledger=[];seen={};duplicates=[];uid=0;counts={}
        for rx in RX[dataset]:
            ri=d['rx_list'].index(rx);counts[rx]={}
            for day,date in enumerate(dates,1):
                di=d['capture_date_list'].index(date);xs=[];ys=[];ids=[];classcounts=[]
                for tx in range(len(d['tx_list'])):
                    raw=np.asarray(d['data'][tx][ri][di][0])[:100]
                    assert raw.ndim==3 and raw.shape[1:]==(256,2)
                    assert np.isfinite(raw).all()
                    x=power_normalize(raw.transpose(0,2,1)).astype(np.float32)
                    classcounts.append(len(x));xs.append(x);ys.append(np.full(len(x),tx,dtype=np.int64))
                    ix=np.arange(uid,uid+len(x),dtype=np.int64);ids.append(ix)
                    for ordinal,(packet,identity) in enumerate(zip(x,ix,strict=True)):
                        h=sha256(packet.tobytes()).hexdigest()
                        if h in seen:duplicates.append(dict(first=seen[h],duplicate=int(identity)))
                        seen[h]=int(identity)
                        ledger.append(dict(packet_id=int(identity),rx=rx,rx_index=RX[dataset].index(rx),day=day,date=date,
                            label=tx,physical_tx=d['tx_list'][tx],cell_packet_index=ordinal,iq_float32_sha256=h))
                    uid+=len(x)
                assert classcounts==old['counts'][rx][str(day)],(dataset,rx,day,classcounts)
                counts[rx][str(day)]=classcounts
                folder=EXEC/'data'/dataset;folder.mkdir(parents=True,exist_ok=True)
                path=folder/f'rx_{rx}_day{day}.npz'
                np.savez(path,x=np.concatenate(xs),y=np.concatenate(ys),ids=np.concatenate(ids))
                cells.append(dict(dataset=dataset,rx=rx,day=day,path=str(path),sha256=digest(path),packets=sum(classcounts)))
                access(stage='pretraining_cache_audit_only',dataset=dataset,rx=rx,day=day,packets=sum(classcounts),equalization='w0')
        if duplicates:
            write(PUB/f'S55_{dataset}_DUPLICATES.json',duplicates)
            raise ValueError('Repeated normalized packet detected; inspect identities before training')
        ledgerpath=PUB/f'S55_{dataset}_PACKETS.csv';write_csv(ledgerpath,ledger)
        datasets[dataset]=dict(source_path=str(source),source_sha256=checksum,tx_names=d['tx_list'],rx_names=RX[dataset],
            dates=dates,counts=counts,packets=uid,ledger=ledgerpath.name,ledger_sha256=digest(ledgerpath),official_manifest_sha256=digest(ROOT/f'05-wisig/out/05-1-{dataset}-manifest.json'))
        ledgers[dataset]=ledger
        del d
        print('S55 canonical w0 cache complete',dataset,uid,flush=True)
    splitrows=[];splits={}
    for dataset in datasets:
        ledger=ledgers[dataset]
        for fold in range(4):
            source,target=receivers(dataset,fold)
            pool=np.array([int(r['packet_id']) for rx in source for day in (1,2) for r in ledger if r['rx']==rx and r['day']==day],dtype=np.int64)
            expected=read(ROOT/f'05-wisig/out/05-1-{dataset}-manifest.json')['checks'][fold]
            for seed in SEEDS:
                tr,va=train_test_split(pool,test_size=.3,random_state=seed)
                assert (len(tr),len(va))==(expected['train'],expected['val'])
                assert not np.intersect1d(tr,va).size
                key=f'{dataset}_f{fold}_s{seed}';path=EXEC/'data'/(key+'.npz');np.savez(path,train=tr,validation=va)
                splits[key]=dict(path=str(path),sha256=digest(path),train_packets=len(tr),validation_packets=len(va),source_rx=source,target_rx=target)
                splitrows.append(dict(dataset=dataset,fold=fold,seed=seed,train_packets=len(tr),validation_packets=len(va),source_rx=source,target_rx=target))
    write_csv(PUB/'S55_SOURCE_SPLITS.csv',splitrows)
    write(FREEZE,dict(status='DATA_VERIFIED',datasets=datasets,cells=cells,splits=splits,
        equalization='w0: official non-equalized compact 256-point preamble',sample_rate_hz=25000000,
        packet_selection='first 100 packets per TX/RX/day, including low-support cells without filtering',
        train_days=[1,2],CR_days=[1,2],CRD_days=[3,4],split_rule='70/30 packet split with registered seed; no session-independence claim',
        subset_overlap='ManyRx/ManySig share TX/RX and signals; not independent datasets',cross_dataset_tx_overlap=sorted(set(datasets['ManyRx']['tx_names'])&set(datasets['ManySig']['tx_names']))))

def cell(dataset,rx,day,purpose,fold,seal_checked=False):
    source,target=receivers(dataset,fold)
    if purpose=='fit':
        if rx not in source or day not in (1,2):raise PermissionError('Target RX/date is forbidden in fit')
    elif purpose=='target':
        if not seal_checked or not (PUB/'S55_FIT_SEAL.json').is_file() or rx not in target:raise PermissionError('Unsealed or illegal target access')
    else:raise ValueError('Unknown data access role')
    freeze=read(FREEZE)
    item=next(r for r in freeze['cells'] if (r['dataset'],r['rx'],r['day'])==(dataset,rx,day))
    if digest(item['path'])!=item['sha256']:raise ValueError('Canonical cache changed')
    with np.load(item['path'],allow_pickle=False) as f:r={k:f[k] for k in f.files}
    r.update(rx=np.full(len(r['y']),RX[dataset].index(rx),dtype=np.int64),day=np.full(len(r['y']),day,dtype=np.int64))
    access(stage=purpose,dataset=dataset,fold=fold,rx=rx,day=day,packets=len(r['y']))
    return r

def source_data(dataset,fold,seed):
    freeze=read(FREEZE);part=freeze['splits'][f'{dataset}_f{fold}_s{seed}']
    if digest(part['path'])!=part['sha256']:raise ValueError('Frozen source split changed')
    blocks=[cell(dataset,rx,day,'fit',fold) for rx in part['source_rx'] for day in (1,2)]
    pool={k:np.concatenate([b[k] for b in blocks]) for k in ('x','y','ids','rx','day')}
    pos={int(identity):i for i,identity in enumerate(pool['ids'])}
    with np.load(part['path'],allow_pickle=False) as f:
        result={role:{k:v[np.array([pos[int(i)] for i in f[role]],dtype=np.int64)] for k,v in pool.items()} for role in ('train','validation')}
    return result

if __name__=='__main__':prepare()
