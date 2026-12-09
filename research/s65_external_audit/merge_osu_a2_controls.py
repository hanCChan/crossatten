"""Add the already sealed S51-C FR and Long-Patch controls to OSU results."""
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'research/s65_external_audit'))
from audit_common import digest, read, write, write_csv, now
from osu_external_baselines import (RESULTS, S50_ZIP, S50_FREEZE, S50_DIR,
                                    S51_ZIP, S51_SEAL, SEED_LABELS, metrics)
S52_FREEZE = ROOT / 'research/s52_balance/results/S52_FINAL_FREEZE.json'
S52_VERIFY = ROOT / 'research/s52_balance/results/S52_VERIFICATION.json'

PREDICTIONS = RESULTS / 'OSU_EXTERNAL_PREDICTIONS.csv'
PER_SEED = RESULTS / 'OSU_EXTERNAL_PER_SEED.csv'
SUMMARY = RESULTS / 'OSU_EXTERNAL_SUMMARY.csv'


def archived_rows() -> list[dict]:
    with zipfile.ZipFile(S51_ZIP) as archive:
        if archive.testzip() is not None:
            raise ValueError('S51-C result archive CRC check failed')
        source = archive.read('research/s51_physics/results/final/S51_C_PREDICTIONS.csv')
    rows = list(csv.DictReader(io.StringIO(source.decode('utf-8-sig'))))
    seal = read(S51_SEAL)
    freeze52 = read(S52_FREEZE)
    verify52 = read(S52_VERIFY)
    if freeze52.get('strategy') != 'A2' or verify52.get('final', {}).get('new_final_fits') != 0 or verify52.get('final', {}).get('sealed_reference_or_new_fits') != 9:
        raise ValueError('S52 no longer confirms the nine existing A2 final fits')
    # HStem-A2 predictions are already included by the main target evaluator.
    # Add only the two additional S51-C architectural controls here.
    required = {'CM-LP-FR-MHA': 'A2-FR', 'Long-Patch-MHA': 'A2-Long-Patch'}
    output = []
    for source_name, method in required.items():
        subset = [r for r in rows if r['model'] == source_name]
        if len(subset) != 3600:
            raise ValueError(f'S51-C packet predictions incomplete for {source_name}')
        jobs = [f for f in seal['fits'] if f['job']['arm'] == source_name]
        if len(jobs) != 3 or {int(f['job']['seed_label']) for f in jobs} != set(SEED_LABELS):
            raise ValueError(f'S51-C checkpoint seal incomplete for {source_name}')
        for row in subset:
            location = {'room': 'indoor', 'indoor': 'indoor', 'outdoor': 'outdoor', 'office': 'office'}[row['environment'].lower()]
            output.append(dict(method=method, method_family_id='ours', seed_label=int(row['seed']),
                               location=location,
                               packet_index=int(row['packet_index']), iq_sha256=row['iq_sha256'],
                               tx=int(row['tx']) - 1, pred_tx=int(row['pred_tx']) - 1))
    return output


def main() -> None:
    if not PREDICTIONS.is_file():
        raise FileNotFoundError('Run the sealed OSU target evaluation first')
    with PREDICTIONS.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    # The S50 diagnostic CSV has no packet_index column. Preserve its frozen
    # within-cell row order and assign the explicit zero-based index here.
    for seed in SEED_LABELS:
        for location in ('indoor', 'outdoor', 'office'):
            cell = [r for r in rows if r['method'] == 'Ma-Spec-Siamese'
                    and int(r['seed_label']) == seed and r['location'] == location]
            if len(cell) != 400:
                raise ValueError(f'S50 Ma prediction cell incomplete: {seed}/{location}')
            for index, row in enumerate(cell):
                row['packet_index'] = index
    already = {r['method'] for r in rows}
    if {'A2-FR', 'A2-Long-Patch'} & already:
        raise ValueError('A2 controls were already merged; preserve the existing result')
    rows.extend(archived_rows())
    freeze = read(S50_FREEZE)
    for location_key, location_name in [('location1', 'indoor'), ('location2', 'outdoor'), ('location3', 'office')]:
        entry = freeze['packet_arrays'][location_key]
        with (S50_DIR / entry['ledger']).open(encoding='utf-8-sig', newline='') as handle:
            ledger = list(csv.DictReader(handle))
        expected = [r['iq_sha256'] for r in ledger]
        for method in sorted({r['method'] for r in rows}):
            for seed in SEED_LABELS:
                cell = sorted((r for r in rows if r['method'] == method and int(r['seed_label']) == seed and r['location'] == location_name),
                              key=lambda r: int(r['packet_index']))
                if len(cell) != 400 or [r['iq_sha256'] for r in cell] != expected:
                    raise ValueError(f'Prediction packets differ from the frozen S50 ledger: {method}/{seed}/{location_name}')
    keys = [(r['method'], int(r['seed_label']), r['location'], int(r['packet_index'])) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate method/seed/location/packet prediction row')
    write_csv(PREDICTIONS, rows)
    cells = []
    for method in sorted({r['method'] for r in rows}):
        family = next(r['method_family_id'] for r in rows if r['method'] == method)
        for seed in SEED_LABELS:
            for location in ('indoor', 'outdoor', 'office'):
                subset = [r for r in rows if r['method'] == method and int(r['seed_label']) == seed and r['location'] == location]
                if len(subset) != 400:
                    raise ValueError(f'Expected 400 packets: {method}/{seed}/{location}')
                result = metrics(np.asarray([int(r['tx']) for r in subset]), np.asarray([int(r['pred_tx']) for r in subset]))
                cells.append(dict(method=method, method_family_id=family, seed_label=seed, location=location,
                                  packets=result['packets'], accuracy_pct=result['accuracy_pct'],
                                  macro_f1_pct=result['macro_f1_pct'], dominant_prediction_fraction=result['dominant_prediction_fraction'],
                                  minimum_class_recall=result['minimum_class_recall']))
    summaries = []
    for method in sorted({r['method'] for r in cells}):
        subset = [r for r in cells if r['method'] == method]
        seed_scores = [np.mean([r['accuracy_pct'] for r in subset if r['seed_label'] == seed]) for seed in SEED_LABELS]
        f1_seed_scores = [np.mean([r['macro_f1_pct'] for r in subset if r['seed_label'] == seed]) for seed in SEED_LABELS]
        summaries.append(dict(method=method, method_family_id=subset[0]['method_family_id'],
                              equal_location_seed_accuracy_pct=float(np.mean([r['accuracy_pct'] for r in subset])),
                              equal_location_seed_macro_f1_pct=float(np.mean([r['macro_f1_pct'] for r in subset])),
                              seed_accuracy_sd_pp=float(np.std(seed_scores, ddof=1)),
                              seed_macro_f1_sd_pp=float(np.std(f1_seed_scores, ddof=1)),
                              target_cells=len(subset), target_packets=len(subset) * 400))
    write_csv(PER_SEED, cells)
    write_csv(SUMMARY, summaries)
    seal_path = RESULTS / 'OSU_FINAL_COMPARISON_SEAL.json'
    write(seal_path, dict(status='PASS', sealed_at=now(), s51_checkpoint_seal_sha256=digest(S51_SEAL),
                          s50_packet_freeze_sha256=digest(S50_FREEZE), prediction_sha256=digest(PREDICTIONS),
                          prediction_rows=len(rows), methods=len(summaries), seeds=list(SEED_LABELS),
                          locations=['indoor', 'outdoor', 'office'], archived_A2_controls_reused=True,
                          no_new_fits=True, source_or_target_IQ_uploaded=False))
    print(json.dumps(dict(status='PASS', prediction_rows=len(rows), summary=summaries), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
