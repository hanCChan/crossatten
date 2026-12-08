"""Historical fixed-target evaluation, with independent all-class metric recomputation."""
from audit_common import *
import time
import math
import numpy as np
import torch
from scipy.signal import resample_poly
from sklearn.neighbors import KNeighborsClassifier
from train import build, setup, features, scores, statistics, verify_registration
from data import source_tensors
from shen_tifs22_native import cis


@torch.inference_mode()
def predict(model, job, x, classifier=None):
    outputs = []
    for block in np.array_split(x, max(1, math.ceil(len(x)/128))):
        if job['method'] == 'Shen-Length-Versatile-CNN':
            block = resample_poly(block.astype(np.float64), 1, 4, axis=-1).astype(np.float32)
        tensor = torch.from_numpy(np.ascontiguousarray(block)).cuda()
        if job['method'] == 'Shen-TIFS22-Triplet-CIS':
            embedding = model(cis(tensor)).cpu().numpy()
            outputs.append(classifier.predict_proba(embedding))
        else:
            outputs.append(scores(model, job, tensor).softmax(1).cpu().numpy())
    return np.concatenate(outputs)


def verify_cohort(cohort):
    registration = verify_registration()
    jobs = [job for job in registration['jobs'] if job['cohort'] == cohort]
    if not jobs:
        raise ValueError('Unregistered cohort')
    fits = []
    for job in jobs:
        result = read(RUNS/job['id']/'result.json')
        if result['job'] != job or result['registration_sha256'] != digest(REGISTRATION):
            raise ValueError('Incomplete/mismatched cohort')
        for name, expected in result['sealed_sha256'].items():
            if digest(RUNS/job['id']/name) != expected:
                raise ValueError('Checkpoint or source evidence changed')
        fits.append(result)
    path = EVIDENCE/'seals'/(cohort+'.json')
    immutable(path, dict(status='ALL_COMPLETE', cohort=cohort, registration_sha256=digest(REGISTRATION), jobs=[job['id'] for job in jobs], result_sha256={job['id']:digest(RUNS/job['id']/'result.json') for job in jobs}, all_source_diagnostics_pass=all(result['G3_diagnostic_pass'] for result in fits)))
    return jobs, fits, path


def evaluate(cohort):
    jobs, fits, seal = verify_cohort(cohort)
    folder = RESULTS/'predictions'/cohort
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder/'COMPLETE.json'
    if marker.exists():
        for name, expected in read(marker)['files_sha256'].items():
            if digest(folder/name) != expected:
                raise ValueError('Preserve original target predictions')
        return
    rows = []
    for job, result in zip(jobs, fits, strict=True):
        setup(job['seed'])
        model = build(job).cuda().eval()
        model.load_state_dict(torch.load(RUNS/job['id']/'model.pt', map_location='cpu', weights_only=True))
        classifier = None
        if job['method'] == 'Shen-TIFS22-Triplet-CIS':
            source, _ = source_tensors(job)
            classifier = KNeighborsClassifier(n_neighbors=15, metric='euclidean', n_jobs=2)
            classifier.fit(features(model, source['train']['clean']), source['train']['y'])
            del source
        raw = legacy_data().target(job['dataset'], job['fold'], seal)
        classes = 6 if job['dataset'] == 'ManySig' else 10
        for task, block in raw.items():
            output = predict(model, job, block['x'], classifier)
            prediction = output.argmax(1)
            name = job['id']+'_'+task+'.npz'
            np.savez_compressed(folder/name, probabilities=output, pred=prediction, y=block['y'], ids=block['ids'], rx=block['rx'])
            # Every recorded RX uses the same registered class set, including absent labels.
            for rx in np.unique(block['rx']):
                use = block['rx'] == rx
                stats = statistics(block['y'][use], prediction[use], classes)
                rows.append(dict(dataset='Federated' if job['dataset'].startswith('Fed_') else job['dataset'], direction=job['dataset'] if job['dataset'].startswith('Fed_') else '', method=job['method'], fold=job['fold'], seed=job['seed'], task=task, rx=int(rx), packets=int(use.sum()), job_id=job['id'], source_diagnostic_pass=result['G3_diagnostic_pass'], prediction_file=name, **stats))
        del raw, model
        torch.cuda.empty_cache()
    write_csv(folder/'PER_RX_METRICS.csv', rows)
    immutable(marker, dict(status='COMPLETE', cohort=cohort, all_fit_seal_sha256=digest(seal), fixed_class_macro_F1=True, target_is_historical=True, no_target_based_selection=True, files_sha256={path.name:digest(path) for path in folder.iterdir() if path.suffix in ('.csv','.npz')}))
    print(now(), 'TARGET_COHORT_COMPLETE', cohort, len(rows), 'RX rows', flush=True)


if __name__ == '__main__':
    for cohort in sorted({job['cohort'] for job in read(REGISTRATION)['jobs']}):
        try:
            evaluate(cohort)
        except FileNotFoundError:
            print('Source cohort still pending:', cohort, flush=True)
