"""Read existing curves/predictions and locate weights; never access target IQ."""
from audit_common import *
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix,f1_score


def main():
    frame=pd.read_csv(ROOT/'research/s61_convergence/evidence/BASELINE_REUSE_FITS.csv').fillna('')
    fits=[]
    metrics=[]
    hashes={}
    seen=set()
    for record in frame.to_dict('records'):
        if record['dataset'] not in ('ManyRx','ManySig'):
            continue
        folder=Path(record['evidence_folder'])
        if str(folder) in seen:
            continue
        seen.add(str(folder))
        classes=10 if record['dataset']=='ManyRx' else 6
        history=folder/'history.csv'
        config=folder/'config.json'
        result=folder/'metrics.json'
        paths=[folder/name for name in ('model.pt','best.pt','checkpoint.pt','model.pth')]
        if record['weight_path']:
            paths.insert(0,Path(record['weight_path']))
        relative=folder.relative_to(ROOT)
        paths.extend(Path('D:/crossatten')/relative/name for name in ('model.pt','best.pt','checkpoint.pt','model.pth'))
        found=list(dict.fromkeys(path for path in paths if path.is_file()))
        curve=pd.read_csv(history) if history.exists() else pd.DataFrame()
        numeric=curve.select_dtypes(include=np.number)
        finite=bool(not numeric.empty and np.isfinite(numeric.to_numpy()).all())
        train_column=next((name for name in ('train_acc','train_accuracy','train_accuracy_pct') if name in curve),None)
        train_accuracy=float(curve[train_column].max()) if train_column else None
        if train_accuracy is not None and train_accuracy<=1:
            train_accuracy*=100
        target_files=[]
        for task in ('CR','CRD'):
            path=folder/('preds_'+task+'.npz')
            if not path.exists():
                continue
            target_files.append(path)
            with np.load(path,allow_pickle=False) as pack:
                receivers=[key for key in pack.files if not key.startswith('y_')]
                for receiver in receivers:
                    probability=pack[receiver]
                    truth=pack['y_'+receiver]
                    if probability.shape!=(len(truth),classes) or not np.isfinite(probability).all():
                        raise ValueError('Invalid historical prediction support: '+str(path))
                    prediction=probability.argmax(1)
                    matrix=confusion_matrix(truth,prediction,labels=np.arange(classes))
                    metrics.append(dict(dataset=record['dataset'],method=record['method'],fold=record['fold'],seed=record['seed'],variant_folder=folder.name,task=task,rx=receiver,packets=len(truth),accuracy_pct=100*float(np.mean(prediction==truth)),macro_f1_pct=100*float(f1_score(truth,prediction,labels=np.arange(classes),average='macro',zero_division=0)),prediction_storage_dtype=str(probability.dtype),confusion_json=json.dumps(matrix.tolist(),separators=(',',':')),evidence=str(path)))
        for path in (history,config,result,*target_files):
            if path.exists():
                hashes[str(path)]=digest(path)
        fits.append(dict(dataset=record['dataset'],method=record['method'],fold=record['fold'],seed=record['seed'],variant_folder=folder.name,source_validation_accuracy_pct=float(record['source_accuracy_pct']),source_history_epochs=len(curve),history_numeric_values_finite=finite,maximum_logged_training_accuracy_pct=train_accuracy,source_predictions_available=(folder/'source_predictions.npz').is_file(),local_checkpoint_candidates_found=len(found),local_checkpoint_paths=';'.join(str(path) for path in found),local_checkpoint_sha256=';'.join(digest(path) for path in found),historical_prediction_files_found=len(target_files),checkpoint_reuse_status='NEEDS_ORIGINAL_SEAL_VERIFICATION' if found else 'PENDING_LOCAL_CHECKPOINT_NOT_FOUND',G3='PENDING_FULL_SOURCE_AND_NATIVE_REVIEW',evidence=str(folder)))
    write_csv(RESULTS/'HISTORICAL_WIFI_ARTIFACT_AUDIT.csv',fits)
    write_csv(RESULTS/'HISTORICAL_WIFI_RECOMPUTED_METRICS.csv',metrics)
    grouped=defaultdict(list)
    for record in fits:
        grouped[(record['dataset'],record['method'])].append(record)
    groups=[dict(dataset=key[0],method=key[1],historical_fit_variants=len(values),local_checkpoints_found=sum(row['local_checkpoint_candidates_found']>0 for row in values),finite_curve_fits=sum(row['history_numeric_values_finite'] for row in values),both_CR_CRD_predictions_present=sum(row['historical_prediction_files_found']==2 for row in values)) for key,values in grouped.items()]
    write(EVIDENCE/'HISTORICAL_WIFI_ARTIFACT_AUDIT.json',dict(time=now(),status='HISTORICAL_ARTIFACT_INVENTORY_NOT_FULL_QUALIFICATION',groups=groups,evidence_files_sha256=hashes,target_IQ_loaded=False,training_performed=False,checkpoint_search_scope='Recorded CSV weight path, original evidence folder, corresponding main workspace folder; full workspace name scan found no ASK/Wave example checkpoint folders. Does not assert unavailable remote archives are deleted.',metric_limitation='Some archived scores are float16. Metrics are recomputed from preserved scores, without inventing higher precision scores or packet IDs. Missing source predictions and original weight seals are not waived.'))
    for row in groups:
        print(json.dumps(row),flush=True)


if __name__=='__main__':
    main()
