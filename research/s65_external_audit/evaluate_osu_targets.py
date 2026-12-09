"""Evaluate the sealed OSU fits against the immutable S50 target packet order."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'research/s65_external_audit'))
import osu_external_baselines as osu
from audit_common import digest, read, write, write_csv, now
from shen_tifs22_native import cis


def sha_complex_crop(iq_channels: np.ndarray) -> str:
    # S50 records hash interleaved little-endian complex64 samples (I,Q),
    # while the cached model arrays are stored channel-first (all I, then Q).
    interleaved = np.ascontiguousarray(iq_channels.T.astype('<f4', copy=False))
    return hashlib.sha256(interleaved.tobytes()).hexdigest()


def evaluate() -> dict:
    plan = osu.verify_registration()
    if not osu.FIT_SEAL.is_file():
        raise PermissionError('All twelve source-only fits must be sealed before target evaluation')
    seal = read(osu.FIT_SEAL)
    if seal.get('status') != 'ALL_SOURCE_FITS_SEALED' or seal.get('registration_sha256') != digest(osu.REG) or seal.get('fit_count') != 12:
        raise PermissionError('OSU source-fit seal is incomplete')
    for job in plan['jobs']:
        osu.verify_fit(job)
    freeze = read(osu.S50_FREEZE)
    results = []
    ma_rows = osu.historical_rows(osu.S50_ZIP, osu.S50_PRED_ENTRY, 'Ma-Spec-Siamese', 'Ma-Spec-Siamese')
    hstem_rows = osu.historical_rows(osu.S51_ZIP, osu.S51_PRED_ENTRY, 'HStem-MHA', 'HStem-A2')
    if len(ma_rows) != 3600 or len(hstem_rows) != 3600:
        raise ValueError('Historical OSU comparator predictions do not contain 3 seeds x 3 x 400')
    results.extend(ma_rows)
    results.extend(hstem_rows)
    location_names = {'location1': 'indoor', 'location2': 'outdoor', 'location3': 'office'}
    for location in ('location1', 'location2', 'location3'):
        item = freeze['packet_arrays'][location]
        data_path = osu.S50_DATA / 'target' / item['filename']
        ledger_path = osu.S50_DIR / item['ledger']
        if digest(data_path) != item['sha256'] or digest(ledger_path) != item['ledger_sha256']:
            raise ValueError(f'Frozen target array or ledger changed: {location}')
        with np.load(data_path, allow_pickle=False) as archive:
            target_x, target_y = archive['x'].copy(), archive['y'].copy()
        with ledger_path.open(encoding='utf-8-sig', newline='') as handle:
            ledger = list(csv.DictReader(handle))
        if target_x.shape != (400, 2, 8192) or target_y.shape != (400,) or len(ledger) != 400:
            raise ValueError(f'Invalid frozen target shape: {location}')
        target_hashes = [sha_complex_crop(packet) for packet in target_x]
        ledger_hashes = [row['iq_sha256'] for row in ledger]
        ledger_y = np.asarray([int(row['zero_based_label']) for row in ledger])
        if target_hashes != ledger_hashes or not np.array_equal(target_y, ledger_y):
            raise ValueError(f'Target packet order/labels differ from frozen S50 ledger: {location}')
        target_tensor = torch.from_numpy(target_x).cuda()
        for job in plan['jobs']:
            model = osu.build_model(job['method'], job['seed']).cuda()
            state = torch.load(osu.RUNS / job['id'] / 'model.pt', map_location='cpu', weights_only=True)
            model.load_state_dict(state)
            model.eval()
            with torch.inference_mode():
                if job['method'] == 'Shen-TIFS22-Triplet-CIS':
                    features = torch.cat([model(cis(block)) for block in target_tensor.split(64)]).cpu().numpy()
                    bank = np.load(osu.RUNS / job['id'] / 'source_knn.npz', allow_pickle=False)
                    pred = KNeighborsClassifier(n_neighbors=15, metric='euclidean', n_jobs=2).fit(
                        bank['features'], bank['labels']).predict(features)
                elif job['method'] in ('FAN', 'IB-RFF'):
                    pred = torch.cat([osu.classify_forward(model, job['method'], block)[0]
                                      for block in target_tensor.split(128)]).argmax(1).cpu().numpy()
                else:
                    pred = torch.cat([model(block) for block in target_tensor.split(128)]).argmax(1).cpu().numpy()
            for index, (row, prediction) in enumerate(zip(ledger, pred, strict=True)):
                results.append(dict(method=job['method'], method_family_id=job['method_family_id'],
                                    seed_label=job['seed_label'], location=location_names[location],
                                    packet_index=index, iq_sha256=row['iq_sha256'],
                                    tx=int(row['zero_based_label']), pred_tx=int(prediction)))
            del model, state, pred
            torch.cuda.empty_cache()
        del target_tensor, target_x, target_y
    prediction_path = osu.RESULTS / 'OSU_EXTERNAL_PREDICTIONS.csv'
    write_csv(prediction_path, results)
    cells = []
    for method in sorted({row['method'] for row in results}):
        family = next(row['method_family_id'] for row in results if row['method'] == method)
        for seed in osu.SEED_LABELS:
            for location in ('indoor', 'outdoor', 'office'):
                subset = [row for row in results if row['method'] == method and row['seed_label'] == seed and row['location'] == location]
                if len(subset) != 400:
                    raise ValueError(f'Expected 400 target packets: {method}/{seed}/{location}')
                stat = osu.metrics(np.asarray([row['tx'] for row in subset]), np.asarray([row['pred_tx'] for row in subset]))
                cells.append(dict(method=method, method_family_id=family, seed_label=seed, location=location,
                                  packets=stat['packets'], accuracy_pct=stat['accuracy_pct'],
                                  macro_f1_pct=stat['macro_f1_pct'], dominant_prediction_fraction=stat['dominant_prediction_fraction'],
                                  minimum_class_recall=stat['minimum_class_recall']))
    summary = []
    for method in sorted({row['method'] for row in cells}):
        subset = [row for row in cells if row['method'] == method]
        seed_accuracy = [np.mean([r['accuracy_pct'] for r in subset if r['seed_label'] == seed]) for seed in osu.SEED_LABELS]
        seed_f1 = [np.mean([r['macro_f1_pct'] for r in subset if r['seed_label'] == seed]) for seed in osu.SEED_LABELS]
        summary.append(dict(method=method, method_family_id=subset[0]['method_family_id'],
                            equal_location_seed_accuracy_pct=float(np.mean([r['accuracy_pct'] for r in subset])),
                            equal_location_seed_macro_f1_pct=float(np.mean([r['macro_f1_pct'] for r in subset])),
                            seed_accuracy_sd_pp=float(np.std(seed_accuracy, ddof=1)),
                            seed_macro_f1_sd_pp=float(np.std(seed_f1, ddof=1)),
                            target_cells=len(subset), target_packets=len(subset) * 400))
    write_csv(osu.RESULTS / 'OSU_EXTERNAL_PER_SEED.csv', cells)
    write_csv(osu.RESULTS / 'OSU_EXTERNAL_SUMMARY.csv', summary)
    write(osu.RESULTS / 'OSU_EXTERNAL_EVALUATION_SEAL.json', dict(
        status='PASS', evaluated_at=now(), registration_sha256=digest(osu.REG),
        all_fit_seal_sha256=digest(osu.FIT_SEAL),
        target_files={role: dict(array_sha256=freeze['packet_arrays'][role]['sha256'],
                                 ledger_sha256=freeze['packet_arrays'][role]['ledger_sha256'])
                      for role in ('location1', 'location2', 'location3')},
        target_hash_rule='interleaved little-endian complex64 I/Q sample bytes, matching S50 packet ledger',
        prediction_rows=len(results), per_seed_location_cells=len(cells), historical_comparators_reused=True,
        no_retraining_or_target_tuning=True, raw_IQ_in_Git=False))
    osu.write(osu.STATUS, dict(time=now(), phase='TARGET_EVALUATION_COMPLETE', prediction_rows=len(results),
                               target_access='one frozen pass after 12-fit seal'))
    print(json.dumps(dict(status='PASS', summary=summary, per_seed_location_cells=len(cells), predictions=len(results)),
                     ensure_ascii=False, indent=2))
    return dict(summary=summary, per_seed=cells, predictions=len(results))


if __name__ == '__main__':
    evaluate()
