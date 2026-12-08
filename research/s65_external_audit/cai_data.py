"""Separate equalized native proxy and frozen non-equalized benchmark sources."""
from audit_common import *
from data import prepare_source
import pickle
import numpy as np
from sklearn.model_selection import train_test_split

CAI_REG=EVIDENCE/'CAI_REGISTRATION.json'
NATIVE_MANIFEST=EVIDENCE/'CAI_NATIVE_DATA.json'


def _load_original():
    metadata=read(ROOT/'research/s55_wisig_hstem/evidence/S55_DATA_FREEZE.json')['datasets']['ManySig']
    path=Path(metadata['source_path'])
    if digest(path)!=metadata['source_sha256']:
        raise ValueError('Official ManySig archive hash differs')
    with path.open('rb') as handle:
        corpus=pickle.load(handle)
    return corpus,metadata


def _cell(corpus,rx_index,tx_index):
    date=sorted(corpus['capture_date_list'])[0]
    day_index=corpus['capture_date_list'].index(date)
    eq_index=corpus['equalized_list'].index(1)
    values=np.asarray(corpus['data'][tx_index][rx_index][day_index][eq_index])
    if values.ndim!=3 or values.shape[1:]!=(256,2) or len(values)<200 or not np.isfinite(values).all():
        raise ValueError('Native equalized source cell is incompatible')
    seed=int(sha256(f'CaiNative|300|{rx_index}|{tx_index}|{date}'.encode()).hexdigest()[:8],16)
    positions=np.random.default_rng(seed).choice(len(values),200,replace=False)
    x=values[positions].transpose(0,2,1).astype(np.float32)
    identity=(rx_index*6+tx_index)*10000+positions.astype(np.int64)
    return x,identity


def native_source():
    path=EXEC/'cai_native/source.npz'
    if not path.exists():
        corpus,metadata=_load_original()
        if len(corpus['rx_list'])!=12 or len(corpus['tx_list'])!=6:
            raise ValueError('Native Cai benchmark requires12RX and6TX')
        arrays={role:{key:[] for key in ('x','y','ids','rx')} for role in ('train','validation')}
        selection=[]
        for rx in range(6):
            blocks=[_cell(corpus,rx,tx) for tx in range(6)]
            x=np.concatenate([block[0] for block in blocks])
            ids=np.concatenate([block[1] for block in blocks])
            y=np.repeat(np.arange(6,dtype=np.int64),200)
            tr,va=train_test_split(np.arange(len(y)),test_size=.2,random_state=32,shuffle=True)
            for role,indices in [('train',tr),('validation',va)]:
                values=dict(x=x[indices],y=y[indices],ids=ids[indices],rx=np.full(len(indices),rx,dtype=np.int64))
                for key,value in values.items():
                    arrays[role][key].append(value)
            selection.append(dict(rx_index=rx,rx=str(corpus['rx_list'][rx]),selected_ids=ids.tolist()))
        output={role+'_'+key:np.concatenate(blocks) for role,fields in arrays.items() for key,blocks in fields.items()}
        path.parent.mkdir(parents=True,exist_ok=True)
        np.savez(path,**output)
        write(NATIVE_MANIFEST,dict(status='SOURCE_ROLES_FROZEN',path=str(path),sha256=digest(path),archive_path=metadata['source_path'],archive_sha256=metadata['source_sha256'],all_RX_names=list(corpus['rx_list']),source_RX_indices=list(range(6)),target_RX_indices=list(range(6,12)),TX_names=list(corpus['tx_list']),equalization=1,days=[sorted(corpus['capture_date_list'])[0]],packets_per_TX_RX=200,source_train_packets=5760,source_validation_packets=1440,selection=selection,extra_power_normalization=False,receiver_split='official compact archive order first6source,last6target; author RX1..12 name mapping not released',limitation='representative reconstructed native6:6 setting, not proven identical published packet/RX realization',archive_preparation='monolithic pickle deserialized by isolated preparer; only source RX cells selected or analyzed before source fitting; no target statistics/model evaluation'))
        del corpus
    if digest(path)!=read(NATIVE_MANIFEST)['sha256']:
        raise ValueError('Native equalized source changed')
    with np.load(path,allow_pickle=False) as pack:
        arrays={role:{key:pack[role+'_'+key].copy() for key in ('x','y','ids','rx')} for role in ('train','validation')}
    if np.intersect1d(arrays['train']['ids'],arrays['validation']['ids']).size:
        raise ValueError('Native source roles overlap')
    return arrays,NATIVE_MANIFEST


def source(job):
    if job['dataset']=='CaiNativeEqualized':
        return native_source()
    return prepare_source(job)


def target(job,seal):
    if read(seal).get('status')!='ALL_COMPLETE':
        raise PermissionError('Every source seed must be sealed')
    if job['dataset']!='CaiNativeEqualized':
        return legacy_data().target(job['dataset'],job['fold'],seal)
    manifest=read(NATIVE_MANIFEST)
    corpus,metadata=_load_original()
    if metadata['source_sha256']!=manifest['archive_sha256'] or list(corpus['rx_list'])!=manifest['all_RX_names']:
        raise ValueError('Native archive mapping differs')
    blocks=[]
    for rx in range(6,12):
        for tx in range(6):
            x,ids=_cell(corpus,rx,tx)
            blocks.append(dict(x=x,ids=ids,y=np.full(len(x),tx,dtype=np.int64),rx=np.full(len(x),rx,dtype=np.int64)))
    result={'NATIVE_6_6_EQ':{key:np.concatenate([block[key] for block in blocks]) for key in ('x','ids','y','rx')}}
    del corpus
    event(stage='Cai_native_target_after_source_seal',seal_sha256=digest(seal),role='native_equalized_target',benchmark_main_table=False)
    return result
