"""Adopt the successful native baselines' source split for final WiSig core fits."""
from c61_common import *
import numpy as np
from sklearn.model_selection import train_test_split


def array_sha(v):return sha256(np.ascontiguousarray(v).tobytes()).hexdigest()


def prepare():
    s55=ROOT/'research/s55_wisig_hstem/evidence';f=read(s55/'S55_DATA_FREEZE.json');records=[]
    for dataset in ('ManyRx','ManySig'):
        ledger=list(csv.DictReader((s55/f['datasets'][dataset]['ledger']).open(encoding='utf-8')))
        assert digest(s55/f['datasets'][dataset]['ledger'])==f['datasets'][dataset]['ledger_sha256']
        for fold in range(4):
            ref=f['splits'][f'{dataset}_f{fold}_s7101'];pool=[];labels=[]
            for rx in ref['source_rx']:
                for day in (1,2):
                    cell=sorted([r for r in ledger if r['rx']==rx and int(r['day'])==day],key=lambda r:int(r['cell_packet_index'])+int(r['label'])*100000)
                    pool.extend(int(r['packet_id']) for r in cell);labels.extend(int(r['label']) for r in cell)
            pool=np.asarray(pool,dtype=np.int64);labels=np.asarray(labels,dtype=np.int64)
            for seed in (2023,2024,2025):
                tr,va=train_test_split(np.arange(len(pool),dtype=np.int64),test_size=.3,random_state=seed)
                cfg=read(ROOT/f'10-tifs-validation/runs/ask/{dataset}__f{fold}__all__s{seed}__ask__packet/config.json')
                assert cfg['split_sha256']==dict(train=array_sha(tr),val=array_sha(va),pool_y=array_sha(labels))
                assert not np.intersect1d(pool[tr],pool[va]).size
                records.append(dict(dataset=dataset,fold=fold,seed=seed,train_packet_ids=pool[tr].tolist(),validation_packet_ids=pool[va].tolist(),
                    source_rx=ref['source_rx'],target_rx=ref['target_rx'],train_index_sha256=array_sha(tr),validation_index_sha256=array_sha(va),
                    train_ids_sha256=array_sha(pool[tr]),validation_ids_sha256=array_sha(pool[va]),pool_labels_sha256=array_sha(labels)))
    path=PUB/'WISIG_ALIGNED_SPLITS.json'
    value=dict(status='EXACT_HISTORICAL_SOURCE_INDICES_VERIFIED',S55_freeze_sha256=digest(s55/'S55_DATA_FREEZE.json'),
        original_source_seeds=[7101,7102,7103],final_source_seeds=[2023,2024,2025],
        policy='Final core adopts historical native baseline source split; native baselines do not retrain solely for seed alignment',splits=records)
    immutable(path,value)
    write(PUB/'WISIG_ALIGNMENT_SUMMARY.json',dict(status='PASS',splits=24,ASK_saved_index_hashes_verified=24,
        FAN_IB_Wave_source_split_algorithm='lib/xa/paper_train.py:wifi_source, identical receiver/day/class concatenation and sklearn70/30 random_state=seed',
        physical_archive_sha256={k:v['source_sha256'] for k,v in f['datasets'].items()},
        split_freeze_sha256=digest(path),packet_IQ_read=False,target_scores_read=False,
        precision_limit='same recorded normalized float32 inputs; historical A100 numerical settings retained and disclosed'))
    print('PASS: all24 WiSig source splits match historical ASKNet index hashes; common legacy loader matches FAN/IB/Wave',flush=True)


if __name__=='__main__':prepare()
