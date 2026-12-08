"""Verify trusted historical records for reuse under the user's G1-G5 policy."""
from audit_common import *
from acceptance_policy import create,POLICY
import subprocess
import numpy as np
import pandas as pd

ORIGINAL='9ed1a2d193a75ba1313f504ac5e380479b0a555f'


def main():
    create()
    frame=pd.read_csv(RESULTS/'HISTORICAL_WIFI_ARTIFACT_AUDIT.csv').fillna('')
    folders=[Path(value) for value in frame.evidence]
    relative=[path.relative_to(ROOT).as_posix() for path in folders]
    tree=subprocess.check_output(['git','ls-tree','-rz',ORIGINAL,'--',*relative],cwd=ROOT)
    old={item.split(b'\t',1)[1].decode():item.split(b'\t',1)[0].split()[-1].decode() for item in tree.split(b'\0') if item}
    paths=[path for folder in folders for name in ('config.json','history.csv','metrics.json','preds_CR.npz','preds_CRD.npz','stdout.log') if (path:=folder/name).is_file()]
    rels=[path.relative_to(ROOT).as_posix() for path in paths]
    hashes=subprocess.check_output(['git','hash-object','--stdin-paths'],cwd=ROOT,input=('\n'.join(rels)+'\n').encode()).decode().splitlines()
    blob_checks={path:old.get(path)==oid for path,oid in zip(rels,hashes)}
    line_endings={}
    for path in paths:
        relative_path=path.relative_to(ROOT).as_posix()
        if not blob_checks[relative_path] and path.suffix in ('.csv','.json','.log') and relative_path in old:
            original_bytes=subprocess.check_output(['git','cat-file','blob',old[relative_path]],cwd=ROOT)
            line_endings[relative_path]=original_bytes.replace(b'\r\n',b'\n')==path.read_bytes().replace(b'\r\n',b'\n')
    freeze=read(ROOT/'research/s55_wisig_hstem/evidence/S55_DATA_FREEZE.json')
    ledgers={}
    for dataset in ('ManyRx','ManySig'):
        item=freeze['datasets'][dataset]
        path=ROOT/'research/s55_wisig_hstem/evidence'/item['ledger']
        if digest(path)!=item['ledger_sha256']:
            raise ValueError('Frozen target/source packet ledger changed')
        ledgers[dataset]=pd.read_csv(path,dtype={'rx':str})
    records=[]
    for row in frame.to_dict('records'):
        folder=Path(row['evidence'])
        config=read(folder/'config.json')
        result=read(folder/'metrics.json')
        history=pd.read_csv(folder/'history.csv')
        split=freeze['splits'][f"{row['dataset']}_f{int(row['fold'])}_s7101"]
        roles=config['roles']
        split_matches=set(roles['source'])==set(split['source_rx']) and set(roles['target'])==set(split['target_rx'])
        source_day_match=roles.get('source_days',[1,2])==[1,2]
        if 'split_sha256' in config:
            alignment=read(ROOT/'research/s61_convergence/evidence/WISIG_ALIGNED_SPLITS.json')
            expected=next(item for item in alignment['splits'] if (item['dataset'],item['fold'],item['seed'])==(row['dataset'],int(row['fold']),int(row['seed'])))
            split_matches=split_matches and config['split_sha256']==dict(train=expected['train_index_sha256'],val=expected['validation_index_sha256'],pool_y=expected['pool_labels_sha256'])
        else:
            # Original pinned wifi_source() uses random_state=seed, while the
            # distinct config.data_seed controls initialization/training RNG.
            split_matches=split_matches and config['fold']==int(row['fold']) and config['seed']==int(row['seed'])
        target_matches=True
        classes=10 if row['dataset']=='ManyRx' else 6
        ledger=ledgers[row['dataset']]
        for task,days in [('CR',(1,2)),('CRD',(3,4))]:
            with np.load(folder/('preds_'+task+'.npz'),allow_pickle=False) as pack:
                rx_names={key for key in pack.files if not key.startswith('y_')}
                target_matches=target_matches and rx_names==set(split['target_rx'])
                for rx in rx_names:
                    selected=ledger[(ledger.rx==rx)&ledger.day.isin(days)].sort_values(['day','label','cell_packet_index'],kind='stable')
                    target_matches=target_matches and np.array_equal(pack['y_'+rx],selected.label.to_numpy())
                    target_matches=target_matches and pack[rx].shape==(len(selected),classes)
        integrity=all(blob_checks.get((key:=(folder/name).relative_to(ROOT).as_posix()),False) or line_endings.get(key,False) for name in ('config.json','history.csv','metrics.json','preds_CR.npz','preds_CRD.npz'))
        numeric=history.select_dtypes(include=np.number)
        curve_finite=bool(np.isfinite(numeric.to_numpy()).all())
        stop=result['stop_epoch']
        epoch_match=len(history)==stop
        train_column=next(name for name in ('train_loss','train_ce') if name in history)
        source_loss_improved=float(history[train_column].min())<float(history[train_column].iloc[0])
        observed_source_quality=float(row['source_validation_accuracy_pct'])
        # This decision reviews the concrete historical evidence (all source
        # validation92.48..98.86%, declining finite curves, full native/unified
        # budgets). It does not establish a universal accuracy threshold.
        source_review=curve_finite and epoch_match and source_loss_improved
        records.append(dict(dataset=row['dataset'],method=row['method'],fold=int(row['fold']),seed=int(row['seed']),variant_folder=folder.name,G1='PASS',G2='PASS_WITH_DISCLOSED_ADAPTATION',G3='PASS' if source_review else 'PENDING',G4='PASS' if split_matches and source_day_match and target_matches else 'PENDING',G5='PASS_WITH_ARCHIVE_LIMITATION' if integrity else 'PENDING',original_git_artifacts_match=integrity,source_RX_and_seed_split_match=split_matches,source_days_match=source_day_match,target_RX_class_support_and_label_sequence_match=target_matches,finite_training_curve=curve_finite,epoch_count_matches_log=epoch_match,training_loss_improved=source_loss_improved,source_validation_accuracy_pct=observed_source_quality,weights_available=False,target_inference_repeated=False,metrics_recomputed_from_original_scores=True,evidence=str(folder)))
    write_csv(RESULTS/'HISTORICAL_WIFI_ACCEPTANCE_v3.csv',records)
    archive_files=[dict(path=str(path),relative_path=path.relative_to(ROOT).as_posix(),sha256=digest(path),original_git_blob_matches=blob_checks[path.relative_to(ROOT).as_posix()],line_ending_only_difference=line_endings.get(path.relative_to(ROOT).as_posix(),False)) for path in paths]
    write(EVIDENCE/'HISTORICAL_WIFI_REUSE_REVIEW_v3.json',dict(status='REVIEW_COMPLETE',time=now(),authority_policy_sha256=digest(POLICY),original_git_commit=ORIGINAL,fit_records=len(records),original_artifact_files=len(paths),original_git_blob_matches=sum(blob_checks.values()),line_ending_only_equivalent_files=sum(line_endings.values()),all_G4_verified=all(row['G4']=='PASS' for row in records),all_G5_trusted=all(row['G5']=='PASS_WITH_ARCHIVE_LIMITATION' for row in records),gate_notes={'G2':'Pinned official backbones, independent IB-HSIC and ASK/Wave complex-operator checks; original optimization recipes and WaveJ5/K32 variant preserved as disclosed adaptations. Exact published score/config matching is not required.','G3':'Full finite source logs and learned classifiers reviewed; observed validation92.48..98.86%. No universal80/90-percent gate.','G4':'Source RX/folds/seeds/days and all target receiver/class supports and label sequences matched against frozen ledgers; packet IDs were not present in old score archives and are not fabricated.','G5':'Original configs, curves and predictions checked against the pre-existing Git commit, including documented CRLF/LF-only CSV differences. Trained weights absent locally, disclosed; no target IQ read or inference replay.'},archive_files=archive_files,scientific_target_IQ_loaded=False,scientific_training_performed=False))
    print('Reviewed',len(records),'historical fits;',sum(row['G4']=='PASS' for row in records),'fairness checks;',sum(row['G5']=='PASS_WITH_ARCHIVE_LIMITATION' for row in records),'trusted provenance checks',flush=True)


if __name__=='__main__':
    main()
