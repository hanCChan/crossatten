"""Original P-H5x160 packets and splits; Confirm and protected RX always denied."""
from s56_common import *
from xa.data import source_split

PROTOCOL=read(ROOT/'configs/protocol.json')
OLD=read(ROOT/'26-long-patch-control/registration.json')
CACHE=Path('D:/crossatten/stage_1/13-mixer-cfo-mechanisms/cache/shen').resolve()
FREEZE=PUB/'S56_DATA_FREEZE.json'
RX=sorted({r for f in PROTOCOL['folds'] for r in f['source']})

def check_role(fold,rx,role,seal_checked=False):
    if fold not in (0,1) or rx in PROTOCOL['blind_receivers_never_open']+PROTOCOL['confirm_receivers']:
        raise PermissionError('S56 excludes Confirm and all protected receivers')
    if role in ('source_audit','fit'):
        if rx not in PROTOCOL['folds'][fold]['source']:raise PermissionError('Held-out RX forbidden during fitting')
    elif role=='target':
        if not seal_checked or not (PUB/'S56_FIT_SEAL.json').exists() or rx not in PROTOCOL['folds'][fold]['dev_val']:
            raise PermissionError('All six source-only fits must be sealed before Dev evaluation')
    else:raise PermissionError('Unregistered data role')
    folder=(CACHE/rx).resolve()
    if folder!=CACHE/rx:raise PermissionError('Cache redirection')
    return folder

def cell(fold,rx,role,seal_checked=False):
    folder=check_role(fold,rx,role,seal_checked)
    frozen=read(FREEZE)['cells'][rx]
    for name,h in frozen['files_sha256'].items():
        if digest(folder/name)!=h:raise ValueError('Frozen cache changed '+rx+'/'+name)
    result={k:np.load(folder/(k+'.npy'),mmap_mode='r',allow_pickle=False) for k in ('x','y','rows')}
    result['ids']=RX.index(rx)*2000+np.arange(2000,dtype=np.int64)
    access(stage=role,fold=fold,rx=rx,packets=2000,seal_checked=seal_checked)
    return result

def prepare():
    if FREEZE.exists():raise FileExistsError('Keep the existing source freeze')
    PUB.mkdir(parents=True,exist_ok=True);(EXEC/'splits').mkdir(parents=True,exist_ok=True)
    cells={};ledger=[];splits={}
    for fold in (0,1):
        train=[];validation=[]
        for rx in PROTOCOL['folds'][fold]['source']:
            folder=check_role(fold,rx,'source_audit')
            values={k:np.load(folder/(k+'.npy'),mmap_mode='r',allow_pickle=False) for k in ('x','y','rows')}
            assert values['x'].shape==(2000,2,8192) and values['x'].dtype==np.float32
            assert np.array_equal(np.bincount(values['y'],minlength=10),np.full(10,200))
            previous=OLD['source_caches'][rx]
            for k,field in (('x','selected_iq_float32_sha256'),('y','selected_labels_sha256'),('rows','selected_rows_sha256')):
                assert array_sha(values[k])==previous[field],(rx,k)
            tr,va=source_split(values['y'],values['rows']);assert (len(tr),len(va))==(1600,400)
            assert not np.intersect1d(tr,va).size
            ids=RX.index(rx)*2000+np.arange(2000,dtype=np.int64)
            train.extend(ids[tr].tolist());validation.extend(ids[va].tolist())
            for i in range(2000):
                ledger.append(dict(packet_id=int(ids[i]),rx=rx,cache_position=i,raw_row=int(values['rows'][i]),
                    label=int(values['y'][i]),physical_tx=int(values['y'][i])+31))
            cells[rx]=dict(fold_source=fold,path=str(folder),files_sha256={k+'.npy':digest(folder/(k+'.npy')) for k in values},
                train_ids_sha256=array_sha(np.asarray(train[-1600:],dtype=np.int64)),
                validation_ids_sha256=array_sha(np.asarray(validation[-400:],dtype=np.int64)))
            access(stage='source_audit',fold=fold,rx=rx,packets=2000)
        p=EXEC/'splits'/f'f{fold}.npz';np.savez(p,train=np.asarray(train,dtype=np.int64),validation=np.asarray(validation,dtype=np.int64))
        assert len(train)==8000 and len(validation)==2000
        splits[str(fold)]=dict(path=str(p),sha256=digest(p),train=8000,validation=2000,
            source_rx=PROTOCOL['folds'][fold]['source'],dev_rx=PROTOCOL['folds'][fold]['dev_val'])
    write_csv(PUB/'S56_PACKET_LEDGER.csv',sorted(ledger,key=lambda r:r['packet_id']))
    references=[]
    for ref in OLD['references']:
        if ref['arm']!='H0':continue
        p=Path(ref['checkpoint']);assert digest(p)==ref['checkpoint_sha256']
        cfg=read(p.parent/'config.json')
        assert cfg['data_seed']==data_seed(ref['fold'],ref['seed']) and cfg['params']==133690
        references.append(dict(**ref,config_sha256=digest(p.parent/'config.json'),
            metrics_sha256=digest(p.parent/'metrics.json'),history_sha256=digest(p.parent/'history.csv')))
    assert len(references)==6
    write(FREEZE,dict(status='SOURCE_DATA_AND_A_REFERENCES_VERIFIED',cells=cells,splits=splits,references=references,
        historical_A_result_path=str(ROOT/'research/hstem_evidence_round3/S46C_RESULTS.json'),
        historical_A_result_sha256=digest(ROOT/'research/hstem_evidence_round3/S46C_RESULTS.json'),
        protocol_sha256=digest(ROOT/'configs/protocol.json'),original_8000_2000_split_unchanged=True,
        packet_ledger_sha256=digest(PUB/'S56_PACKET_LEDGER.csv'),RX_order=RX,
        Confirm_IQ_access=False,protected_IQ_access=False,held_RX_prediction_before_six_seal=False))
    print('S56 original10 RX source caches, packet IDs, two splits and six A checkpoints verified',flush=True)

def source_data(fold):
    freeze=read(FREEZE);split=freeze['splits'][str(fold)];assert digest(split['path'])==split['sha256']
    parts=[cell(fold,rx,'fit') for rx in split['source_rx']]
    pool={k:np.concatenate([v[k] for v in parts]) for k in ('x','y','rows','ids')}
    pool['rx']=np.concatenate([np.full(2000,i,dtype=np.int64) for i in range(5)])
    positions={int(x):i for i,x in enumerate(pool['ids'])}
    with np.load(split['path'],allow_pickle=False) as f:
        result={role:{k:values[[positions[int(i)] for i in f[role]]] for k,values in pool.items()} for role in ('train','validation')}
    return result

if __name__=='__main__':prepare()
