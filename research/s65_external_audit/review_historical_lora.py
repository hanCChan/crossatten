"""Reuse sealed LoRa predictions and source logs; never load target waveforms."""
from audit_common import *
from acceptance_policy import create, POLICY
import numpy as np
import pandas as pd


def main():
    create()
    archive, records, measured = {}, [], []

    def bind(path, expected=None):
        path = Path(path)
        checksum = digest(path)
        if expected is not None and checksum != expected:
            raise ValueError('Historical seal mismatch: '+str(path))
        archive[str(path)] = dict(path=str(path), sha256=checksum,
                                 relative_path=path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else 'execution/'+path.parent.name+'/'+path.name)

    def curve(folder, result, accuracy, epoch_count, selected, train_column, history_name='history.csv'):
        path = folder/history_name
        bind(path)
        history = pd.DataFrame(read(path)) if path.suffix == '.json' else pd.read_csv(path)
        numeric = history.select_dtypes(include=np.number).dropna(axis=1, how='all')
        finite = bool(np.isfinite(numeric.to_numpy()).all())
        improved = float(history[train_column].min()) < float(history[train_column].iloc[0])
        budget = len(history) == epoch_count and 0 < selected <= epoch_count
        # Concrete source evidence review, not an accuracy80/90 or target-score gate.
        collapsed = accuracy <= 15
        gate = 'FAIL' if collapsed or not finite else 'PASS' if improved and budget else 'PENDING'
        return dict(G3=gate, finite_source_curve=finite, source_objective_improved=improved,
                    epoch_count_verified=budget, source_accuracy_pct=accuracy,
                    epochs_completed=epoch_count, selected_epoch=selected)

    def scores(path, expected, dataset, method, fold, seed, task, rx, labels=None, rows=None):
        bind(path, expected)
        with np.load(path, allow_pickle=False) as pack:
            logits, y = pack['logits'], pack['y']
            if labels is not None and not np.array_equal(y, labels):
                raise ValueError('Historical target label sequence differs')
            if rows is not None:
                key = 'hdf_rows' if 'hdf_rows' in pack else 'rows'
                if not np.array_equal(pack[key], rows):
                    raise ValueError('Historical target packet rows differ')
            if logits.shape != (len(y), 10) or not np.isfinite(logits).all():
                raise ValueError('Invalid historical class-score tensor')
            pred = logits.argmax(1)
            cm = np.bincount(10*y+pred, minlength=100).reshape(10, 10)
            f1 = np.divide(2*cm.diagonal(), cm.sum(0)+cm.sum(1), out=np.zeros(10), where=(cm.sum(0)+cm.sum(1))>0)
            measured.append(dict(dataset=dataset, method=method, fold=fold, seed=seed,
                                 task=task, rx=rx, packets=len(y), accuracy_pct=100*float((pred==y).mean()),
                                 macro_f1_pct=100*float(f1.mean()), confusion_json=json.dumps(cm.tolist(), separators=(',', ':'))))
            return y.copy(), pack['rows'].copy() if 'rows' in pack else None

    def add(dataset, method, fold, seed, folder, source, g4=True, note=''):
        records.append(dict(dataset=dataset, method=method, fold=fold, seed=seed,
                            G1='PASS_WITH_DISCLOSED_ADAPTATION', G2='PASS_WITH_DISCLOSED_ADAPTATION',
                            **source, G4='PASS' if g4 else 'PENDING', G5='PASS',
                            weights_available=True, target_inference_repeated=False,
                            evidence=str(folder), adaptation=note))

    # TMC: retained official CE/DANN, FAN/IB and ASK cohorts; compare all packets
    # with the pre-existing HStem predictions, not with a newly drawn target set.
    base = ROOT/'24-lora-external-audit/phase2/budget_update'
    physical = Path('D:/crossatten/worktrees/s24-lora-external-audit')/base.relative_to(ROOT)
    proof_path = base/'FINAL_INTEGRITY.json'
    bind(proof_path)
    proof = read(proof_path)
    lookup = {(item['job'], item['rx']):item['sha256'] for item in proof['predictions']}
    baseline = {}
    for (job, rx), checksum in lookup.items():
        if job.startswith('h0__native__'):
            path = physical/'predictions'/job/(rx+'.npz')
            bind(path, checksum)
            fold = int(job.split('__f')[1].split('__')[0])
            with np.load(path, allow_pickle=False) as pack:
                baseline[fold, rx] = (pack['y'].copy(), pack['rows'].copy())
    old = pd.read_csv(ROOT/'research/s61_convergence/evidence/BASELINE_REUSE_FITS.csv').fillna('')
    for row in old[old.dataset=='TMC'].to_dict('records'):
        method, fold, seed = row['method'], int(row['fold']), int(row['seed'])
        folder = Path(row['evidence_folder'])
        bind(Path(row['weight_path']))
        if method == 'Ma':
            done = read(folder/'DONE.json')
            bind(folder/'DONE.json')
            bind(folder/'selected.pt', done['weights'])
            bind(folder/'HISTORY.json', done['history'])
            source = curve(folder, done, float(row['source_accuracy_pct']), done['epochs'], done['selected_epoch'], 'train_loss', 'HISTORY.json')
            output = read(ROOT/'research/s42_lora_baselines/evidence/RESULTS.json')
            for name, checksum in output['predictions'].items():
                if name.startswith(f'f{fold}_s{seed}_'):
                    rx = name[len(f'f{fold}_s{seed}_'):-4]
                    scores(Path('D:/crossatten/.execution-s42/ma/predictions')/name, checksum,
                           'TMC', method, fold, seed, 'CR', rx, *baseline[fold, rx])
        else:
            result = read(folder/'metrics.json')
            bind(folder/'metrics.json')
            bind(folder/'config.json', result['config_sha256'])
            bind(Path(row['weight_path']), result['checkpoint_sha256'])
            source = curve(folder, result, float(row['source_accuracy_pct']), result['epochs'], result['best_epoch'], 'train_tx_ce', 'history_attempt1.csv')
            job = folder.name
            for (candidate, rx), checksum in lookup.items():
                if candidate == job:
                    scores(physical/'predictions'/job/(rx+'.npz'), checksum, 'TMC', method,
                           fold, seed, 'CR', rx, *baseline[fold, rx])
        add('TMC', method, fold, seed, folder, source,
            note='Fixed P-H5x160 source/target protocol. Original native recipes retained; Ma finite-tap/Jakes simulator is disclosed.')

    # TIFS22: all original source candidates, including failed seeds, remain.
    s53 = ROOT/'research/s53_shen_tifs2022'
    seal_path = s53/'evidence/S53_ACTIVE_CHECKPOINT_SEAL.json'
    bind(seal_path)
    seal = read(seal_path)
    evaluation_path = s53/'results/S53_EVALUATION_SEAL.json'
    bind(evaluation_path)
    evaluation = read(evaluation_path)
    if evaluation['provenance']['checkpoint_seal_sha256'] != digest(seal_path):
        raise ValueError('TIFS22 evaluation/source binding changed')
    source_table = pd.read_csv(s53/'analysis/S53_SOURCE_CONVERGENCE.csv')
    names = {'FAN-stage1':'FAN', 'IB-RFF-stage2':'IB-RFF', 'Ma-Spec-Siamese':'Ma-Spec-Siamese',
             'Shen-CIS-CE':'Shen-CIS-CE', 'WaveMLP-adapted':'WaveMLP-adapted'}
    for result in seal['fits']:
        job = result['job']
        if job['arm'] not in names:
            continue
        folder = Path('D:/crossatten/.execution-s53/runs')/job['id']
        for name, checksum in result['sealed_sha256'].items():
            bind(folder/name, checksum)
        source_row = source_table[(source_table.method==job['arm'])&(source_table.seed==job['seed_label'])].iloc[0]
        source = curve(folder, result, float(source_row.validation_clean_accuracy_pct), result['epochs_completed'], result['selected_epoch'], 'training_loss')
        display = 'Ma-Spec-Siamese-S53' if job['arm']=='Ma-Spec-Siamese' else names[job['arm']]
        add('TIFS22', display, 0, job['seed_label'], folder, source,
            note='Fixed S53 source360/40 packets per class; original method representation retained, historical TF32 evaluation disclosed.')
        for item in evaluation['predictions']:
            if (item['method'], item['seed']) == (job['arm'], job['seed_label']):
                ledger = pd.read_csv(item['packet_ledger'])
                scores(Path(item['path']), item['sha256'], 'TIFS22', display, 0,
                       job['seed_label'], 'Channel', item['scenario'], ledger.label.to_numpy())

    # The historical76.838% Ma row is the separate S61 full repair, not S53.
    s61 = ROOT/'research/s61_convergence'
    seal_path = s61/'evidence/EXTERNAL_ALL_FITS_SEAL.json'
    evaluation_path = s61/'results/EXTERNAL/EVALUATION_SEAL.json'
    bind(seal_path)
    bind(evaluation_path)
    evaluation = read(evaluation_path)
    if evaluation['all_fit_seal_sha256'] != digest(seal_path):
        raise ValueError('S61 repair evaluation/source binding differs')
    for name in ('EXTERNAL_SOURCE_GRID.json','EXTERNAL_SOURCE_DECISION.json','EXTERNAL_REGISTRATION.json'):
        bind(s61/'evidence'/name)
    for result in read(seal_path)['fits']:
        job = result['job']
        folder = Path('D:/crossatten/.execution-s61/runs')/job['id']
        for name, checksum in result['sealed_sha256'].items():
            bind(folder/name, checksum)
        source = curve(folder, result, result['source_accuracy_pct'], result['epochs_completed'], result['selected_epoch'], 'training_objective')
        add('TIFS22', job['method'], 0, job['seed_label'], folder, source,
            note='S61 separate complete source-selected recipe, lr0.0001,160epochs, clean source-CE selection; finite budget and residual source optimization uncertainty disclosed. Not the older S53 cohort and not S65 native-validation repair.')
        for name, checksum in evaluation['files_sha256'].items():
            if name.startswith(job['id']+'_') and name.endswith('.npz'):
                scene = name[len(job['id'])+1:-4]
                ledger = pd.read_csv(s53/'evidence'/('S53_'+scene+'_PACKETS.csv'))
                scores(s61/'results/EXTERNAL'/name, checksum, 'TIFS22', job['method'], 0,
                       job['seed_label'], 'Channel', scene, ledger.label.to_numpy())
    for folder in Path('D:/crossatten/.execution-s61/runs').glob('Xsource_*'):
        for name in ('model.pt','config.json','history.csv','result.json'):
            if (folder/name).is_file():bind(folder/name)

    # Federated: source class learning and target generalization are separate.
    target_ledger = pd.read_csv(ROOT/'research/s59_cross_hardware/evidence/S59_TARGET_PACKETS.csv')
    for project, execution, seal_name, eval_name in [
        ('s59_cross_hardware', '.execution-s59b', 'S59_ALL_FITS_SEAL.json', 'S59_EVALUATION_SEAL.json'),
        ('s60_external', '.execution-s60a', 'S60A_ALL_FITS_SEAL.json', 'EVALUATION_SEAL.json')]:
        project_root = ROOT/'research'/project
        seal_path = project_root/'evidence'/seal_name
        evaluation_path = project_root/'results'/eval_name
        bind(seal_path)
        bind(evaluation_path)
        evaluation = read(evaluation_path)
        if evaluation.get('all18_seal_sha256', evaluation.get('all_fits_seal_sha256')) != digest(seal_path):
            raise ValueError('Federated source/evaluation seal binding differs')
        for result in read(seal_path)['fits']:
            job = result['job']
            if job['arm'] not in ('Shen-CE-common-band', 'Ma-SingleRX', 'FAN', 'IB-RFF'):
                continue
            folder = Path('D:/crossatten')/execution/'runs'/job['id']
            for name, checksum in result['sealed_sha256'].items():
                bind(folder/name, checksum)
            history = pd.read_csv(folder/'history.csv')
            accuracy = result.get('selected_source_accuracy_pct', float(history.loc[history.epoch==result['selected_epoch'], 'source_accuracy_pct'].iloc[0]))
            source = curve(folder, result, accuracy, result['epochs_completed'], result['selected_epoch'],
                           'training_view_CE' if project=='s59_cross_hardware' else 'training_objective')
            add('Federated', job['arm'], job['direction'], job['seed_label'], folder, source,
                note='Same S59 packets/classes and source-only selection. Shen uses disclosed A2; Ma is from-scratch single-RX channel/Siamese adaptation, not the full multi-RX/pretraining protocol.')
            name = job['id']+'.npz'
            rx = job['target_rx']
            selected = target_ledger[target_ledger.file.str.lower().str.contains('rtl' if rx=='RTL' else 'n210')]
            scores(project_root/'results'/name, evaluation['files_sha256'][name], 'Federated', job['arm'],
                   job['direction'], job['seed_label'], 'CR', rx, selected.class_index.to_numpy(), selected.hdf_row.to_numpy())

    write_csv(RESULTS/'HISTORICAL_LORA_ACCEPTANCE_v3.csv', records)
    write_csv(RESULTS/'HISTORICAL_LORA_RECOMPUTED_METRICS.csv', measured)
    write(EVIDENCE/'HISTORICAL_LORA_REUSE_REVIEW_v3.json', dict(status='REVIEW_COMPLETE', time=now(),
          authority_policy_sha256=digest(POLICY), fits=len(records), target_RX_fit_cells=len(measured),
          source_gate_counts=pd.Series([r['G3'] for r in records]).value_counts().to_dict(),
          core_evidence=['phase2/DANN_PARITY.json', 'phase2/ENGINEERING_TESTS.json', 'IBRFF_IMPLEMENTATION_CHECK.json',
                         'MA_IMPLEMENTATION_CHECK.json', 'WIFI_OFFICIAL_IMPLEMENTATION_CHECK.json'],
          archive_files=list(archive.values()), target_IQ_loaded=False, new_training_updates=0,
          target_accuracy_used_for_source_qualification=False, published_accuracy_required=False,
          limitations='TIFS22 original score files do not contain packet IDs; their original seals and ordered ledger labels are verified, and missing IDs are not invented. Native optimizer/input adaptations are disclosed.'))
    print('Reviewed LoRa source fits',len(records),'prediction cells',len(measured),flush=True)


if __name__=='__main__':
    main()
