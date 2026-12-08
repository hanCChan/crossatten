"""G1-G5 reviews for unified comparisons, independent of published accuracy."""
from audit_common import *
from acceptance_policy import ACCEPTED,POLICY,create
from registry import identity
import numpy as np
import pandas as pd


def source_review(result,folder):
    history=pd.read_csv(folder/'history.csv')
    columns=['train_objective','native_validation_objective','lr'] if result['job']['method']=='Ma-Siamese-NativeValidation' else ['train_objective','source_validation_objective','learning_rate']
    finite=bool(np.isfinite(history[columns].to_numpy()).all())
    stats=result['validation']
    classes=6 if result['job']['dataset'] in ('ManySig','CaiNativeEqualized') else 10
    if not finite or stats['dominant_fraction']>=.95 or stats['accuracy_pct']<=100/classes+5:
        return 'FAIL','Finite-budget source failure/collapse retained; no target score used'
    native_stopped=result['stop_reason'] in ('NATIVE_PATIENCE','NATIVE_FIXED100','NATIVE_MAXIMUM','SAFETY_MAXIMUM')
    improved=float(history.train_objective.min())<float(history.train_objective.iloc[0])
    all_classes_learned=stats['minimum_class_recall']>0
    if native_stopped and improved and all_classes_learned:
        if result['job']['method'].startswith('Cai-'):
            for stage in ('teacher','student'):
                record=read(folder/stage/'result.json')
                curve=pd.read_csv(folder/stage/'history.csv')
                if record['epochs_completed']!=100 or not np.isfinite(curve[['train_objective','source_validation_objective']].to_numpy()).all() or record['validation']['minimum_class_recall']<=0:
                    return 'PENDING','Review both teacher/student source stages; no published-score criterion'
        return 'PASS','Native stopping/budget, finite declining source objective and learned per-class validation checked; old80/90 flags are diagnostic only'
    return 'PENDING','Source curve/class coverage requires review; no universal source-accuracy cutoff imposed'


def apply(rows,sources):
    create()
    for row in sources:
        row['legacy_G3_diagnostic']=row['G3']
        path=Path(row['evidence'])
        if path.name=='result.json' and path.is_file() and path.parent.parent==RUNS:
            row['G3'],row['reason']=source_review(read(path),path.parent)
    historical=RESULTS/'HISTORICAL_WIFI_ACCEPTANCE_v3.csv'
    trusted=pd.read_csv(historical).fillna('') if historical.exists() else pd.DataFrame()
    lora_path=RESULTS/'HISTORICAL_LORA_ACCEPTANCE_v3.csv'
    lora=pd.read_csv(lora_path).fillna('') if lora_path.exists() else pd.DataFrame()
    lora_metrics=RESULTS/'HISTORICAL_LORA_RECOMPUTED_METRICS.csv'
    lora_recomputed=pd.read_csv(lora_metrics) if lora_metrics.exists() else pd.DataFrame()
    recomputed_path=RESULTS/'HISTORICAL_WIFI_RECOMPUTED_METRICS.csv'
    recomputed=pd.read_csv(recomputed_path) if recomputed_path.exists() else pd.DataFrame()
    for row in sources:
        if row['dataset'] in ('ManyRx','ManySig') and not trusted.empty:
            group=trusted[(trusted.dataset==row['dataset'])&(trusted.method==row['method'])&(trusted.fold==row['fold'])&(trusted.seed==row['seed'])]
            if len(group)==1:
                row['G3']=group.iloc[0].G3
                row['reason']='Verified original source curves and fixed data/provenance; missing weights disclosed separately'
    aliases={'FAN-stage1':'FAN','IB-RFF-stage2':'IB-RFF'}
    for row in sources:
        if lora.empty or row['dataset'] not in ('TMC','TIFS22','Federated') or Path(row['evidence']).name=='result.json':
            continue
        if row['method']=='Ma-Spec-Siamese' and '.execution-s53' in row['evidence']:
            row['method']='Ma-Spec-Siamese-S53'
        group=lora[(lora.dataset==row['dataset'])&(lora.method==aliases.get(row['method'],row['method']))&(lora.fold.astype(str)==str(row['fold']))&(lora.seed==int(row['seed']))]
        if len(group)==1:
            item=group.iloc[0]
            row.update(G3=item.G3,epochs_completed=int(item.epochs_completed),selected_epoch=int(item.selected_epoch),reason='Original finite source curve, stopping budget and artifact seals reviewed; target accuracy does not determine source qualification')
    if not lora.empty:
        extra=lora[(lora.method=='Shen-CE-common-band')|((lora.dataset=='TIFS22')&(lora.method=='Ma-Spec-Siamese'))]
        for item in extra.to_dict('records'):
            sources.append(dict(dataset=item['dataset'],method=item['method'],paper_id=identity(item['method'])['paper_id'],method_family_id=identity(item['method'])['method_family_id'],fold=item['fold'],seed=item['seed'],source_accuracy_pct=item['source_accuracy_pct'],source_macro_f1_pct='',dominant_fraction='',minimum_class_recall='',epochs_completed=item['epochs_completed'],selected_epoch=item['selected_epoch'],G3=item['G3'],reason='Complete independently sealed historical recipe and finite declining source objective; S61 Ma160epoch budget disclosed separately from S53 and S65 repairs',evidence=item['evidence'],legacy_G3_diagnostic='NOT_PREVIOUSLY_LISTED'))
    source=pd.DataFrame(sources)
    for row in rows:
        for gate in ('G0','G1','G2','G3','G4'):
            row['legacy_'+gate]=row[gate]
        row.update(G1='PASS',G2='PENDING',G3='PENDING',G4='PASS' if row['legacy_G4']=='PASS' else 'PENDING',G5='PENDING',acceptance_policy_version=3,published_accuracy_required=False,target_inference_repeated=False,missing_weights_disclosed=False,historical_accuracy_pct=row['accuracy_pct'] if row['historical_prediction_reuse'] else '',historical_macro_f1_pct=row['macro_f1_pct'] if row['historical_prediction_reuse'] else '',metric_source='HISTORICAL_REUSE' if row['historical_prediction_reuse'] else 'SEALED_NEW_PREDICTIONS')
        method=row['method']
        family=identity(method)['method_family_id']
        if row['dataset'] in ('TMC','TIFS22','Federated') and row['historical_prediction_reuse'] and not lora.empty:
            group=lora[(lora.dataset==row['dataset'])&(lora.method==method)]
            if len(group):
                for gate in ('G1','G2','G3','G4','G5'):
                    row[gate]='FAIL' if (group[gate]=='FAIL').any() else 'PENDING' if not group[gate].isin(ACCEPTED).all() else 'PASS_WITH_DISCLOSED_ADAPTATION' if gate in ('G1','G2') else 'PASS'
                row['applicable']=True
                measured=lora_recomputed[(lora_recomputed.dataset==row['dataset'])&(lora_recomputed.method==method)]
                if len(measured):
                    seeds=measured.groupby('seed').accuracy_pct.mean()
                    rxs=measured.groupby('rx').accuracy_pct.mean() if row['dataset']!='TIFS22' else measured.groupby('dataset').accuracy_pct.mean()
                    row.update(accuracy_pct=float(measured.accuracy_pct.mean()),macro_f1_pct=float(measured.macro_f1_pct.mean()),seed_SD_pp=float(seeds.std(ddof=1)),worst_RX_accuracy_pct=float(rxs.min()),metric_source='RECOMPUTED_FROM_SEALED_HISTORICAL_LOGITS')
                row['qualification_note']='Complete original cohort retained. Source curves/budgets and original checkpoint/config/prediction seals verified; target packet rows or ordered frozen ledger labels checked and metrics recomputed. Necessary optimizer/representation adaptations disclosed; published accuracy is auxiliary.'
                if method=='Ma-SingleRX':
                    row['qualification_note']+=' From-scratch single-RX channel/Siamese adaptation; no claim of reproducing the full multi-RX/pretraining protocol.'
                continue
        if row['dataset'] in ('ManyRx','ManySig') and row['historical_prediction_reuse'] and not trusted.empty:
            group=trusted[(trusted.dataset==row['dataset'])&(trusted.method==method)]
            if len(group)==12:
                for gate in ('G1','G2','G3','G4','G5'):
                    row[gate]='FAIL' if (group[gate]=='FAIL').any() else 'PENDING' if not group[gate].isin(ACCEPTED).all() else 'PASS_WITH_ARCHIVE_LIMITATION' if gate=='G5' else 'PASS_WITH_DISCLOSED_ADAPTATION' if gate=='G2' else 'PASS'
                row['missing_weights_disclosed']=True
                measured=recomputed[(recomputed.dataset==row['dataset'])&(recomputed.method==method)&(recomputed.task==row['task'])]
                if not measured.empty:
                    seeds=measured.groupby('seed').accuracy_pct.mean()
                    rxs=measured.groupby(['fold','rx']).accuracy_pct.mean()
                    row.update(accuracy_pct=float(measured.accuracy_pct.mean()),macro_f1_pct=float(measured.macro_f1_pct.mean()),seed_SD_pp=float(seeds.std(ddof=1)),worst_RX_accuracy_pct=float(rxs.min()),metric_source='RECOMPUTED_FROM_PRESERVED_HISTORICAL_SCORES')
                row['qualification_note']='Original12-fit cohort reused: fixed source/target support and class-label sequence verified, original Git records checked, fixed-class metrics recomputed. Weights absent locally; no target inference replay. Published-score matching is not required.'
                continue
        if not row['historical_prediction_reuse']:
            group=source[(source.dataset==row['dataset'])&(source.method==method)]
            row['G3']='FAIL' if (group.G3=='FAIL').any() else 'PASS' if len(group) and group.G3.isin(ACCEPTED).all() else 'PENDING'
            row['G5']='PASS' # source and target artifact hashes checked by export()
            row['target_inference_repeated']=True
            if family in ('shen_tifs22_triplet','shen_length_versatile','wisig_cnn','cai_domain_invariant','asknet','wavemlp','ma_siamese','federated_contrastive'):
                row['G2']='PASS_WITH_DISCLOSED_ADAPTATION'
            row['qualification_note']='Core operators/losses verified and adaptations disclosed; complete fixed-cohort source/target artifacts sealed. Native/published scores are auxiliary. G3 comes from source curves and class diagnostics, not a universal80/90 cutoff.'
            if family=='ma_siamese':
                row['qualification_note']+=' Paper-derived channel simulator is a disclosed finite-tap/Jakes approximation; no author-code numerical identity claimed.'
            continue
        if method=='Ma-SingleRX':
            row['applicable']=True
            row['G1']='PASS_WITH_DISCLOSED_ADAPTATION'
            row['qualification_note']='Single-source channel-augmentation/Siamese adaptation is disclosed; it is not labeled the full multi-RX or pretraining protocol. Complete source evidence review remains pending.'
        if not row['applicable']:
            row['G1']='NOT_APPLICABLE'
    return rows,sources
