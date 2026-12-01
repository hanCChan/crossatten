"""Extend the frozen S48-A study with its six matching S46-C checkpoints."""
from collections import defaultdict
import csv
from pathlib import Path
import sys
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from common import HERE, JOBS, ROOT, csv_write, read, sha, source_iq, write
from s46c_report import model_for, verify_seal
from s48a import (
    FEATURES, REG, accuracy_drop, balanced_mean, conditions, decomposition,
    diagnostics, iq_tensor, margin, predict,
)

EXECUTION = HERE / 'S48A_EXECUTION.json'
RESULTS = HERE / 'S46C_RESULTS.json'
WORK = HERE / 'scratch' / 's48b'
CONDITION_FIELDS = ('family', 'strength', 'reference')
ARMS = ('H0', 'LP', 'FR')
PAIRS = (('H0', 'LP'), ('H0', 'FR'), ('FR', 'LP'))


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def condition_key(row):
    return tuple(row[field] for field in CONDITION_FIELDS)


def load_inputs():
    _, seal = verify_seal()
    results = read(RESULTS)
    seal_digest = sha(HERE / 'S46C_SEAL.json')
    if results['status'] != 'COMPLETE' or results['source_seal_sha256'] != seal_digest:
        raise ValueError('S46-C unified evaluation must match the six-fit seal')
    registration = read(REG)
    frozen = read(EXECUTION)
    if frozen['status'] != 'COMPLETE' or sha(REG) != frozen['registration_sha256']:
        raise ValueError('S48-A execution does not match the frozen design')
    for name, digest in registration['code_sha256'].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f'Frozen analysis code changed: {name}')
    source_tables = ['S48A_FEATURES.csv', 'S48A_DECOMPOSITION.csv', 'S48A_DECISIONS.csv']
    for name, digest in frozen['packet_margin_files'].items():
        if sha(HERE / 'scratch' / 's48a' / name) != digest:
            raise ValueError(f'Archived packet margin digest mismatch: {name}')
    binding = dict(s48a_registration_sha256=sha(REG), s48a_execution_sha256=sha(EXECUTION),
        s46c_seal_sha256=seal_digest, s46c_results_sha256=sha(RESULTS),
        code_sha256=sha(__file__), archived_table_sha256={name:sha(HERE/name) for name in source_tables})
    lock = HERE / 'S48B_BINDING.json'
    if lock.exists() and read(lock) != binding:
        raise ValueError('Existing S48-B work is bound to different inputs')
    if not lock.exists():
        write(lock, binding)
    return registration, seal, binding


def logit_diagnostics(clean, changed, labels, receiver_ids, clean_scale):
    before = margin(clean, labels)
    after = margin(changed, labels)
    if clean_scale <= 1e-10:
        raise ValueError('Degenerate clean logit scale')
    result = accuracy_drop(clean, changed, labels, receiver_ids)
    result.update(
        clean_margin=balanced_mean(before, labels, receiver_ids),
        perturbed_margin=balanced_mean(after, labels, receiver_ids),
        margin_loss=balanced_mean(before - after, labels, receiver_ids),
        clean_logit_rms=clean_scale,
        normalized_clean_margin=balanced_mean(before / clean_scale, labels, receiver_ids),
        normalized_perturbed_margin=balanced_mean(after / clean_scale, labels, receiver_ids),
        normalized_margin_loss=balanced_mean((before - after) / clean_scale, labels, receiver_ids),
    )
    correctness = clean.argmax(1) == labels
    errors = changed.argmax(1) != labels
    return result, before, after, correctness, errors


def run_fit(fold, seed, registration, seal, binding):
    destination = WORK / f'f{fold}_s{seed}.json'
    if destination.exists():
        existing = read(destination)
        if existing['binding'] != binding:
            raise ValueError(f'Incompatible completed S48-B fold/seed: {destination.name}')
        if existing['packet_csv_sha256'] != sha(destination.with_name(destination.stem+'_packets.csv')):
            raise ValueError('Resumed packet margins do not match the completed fit')
        return existing

    manifest = [cell for cell in registration['packet_manifest'] if cell['fold'] == fold]
    raw = np.concatenate([source_iq(fold, cell['rx'], np.array(cell['cache_indices']),
        'source_validation', cell['selected_iq_sha256']) for cell in manifest])
    labels = np.concatenate([cell['labels'] for cell in manifest])
    receiver_ids = np.repeat(np.arange(5), 50)
    identities = [(cell['rx'], packet, tx) for cell in manifest
                  for packet, tx in zip(cell['raw_packet_ids'], cell['labels'])]
    old = defaultdict(list)
    for row in read_csv(HERE/'scratch'/'s48a'/f'f{fold}_s{seed}_packets.csv'):
        old[condition_key(row), row['arm']].append(row)
    model = model_for('FR', fold, seed, seal)
    baseline = predict(model, raw, registration['batch'])
    logits64 = baseline['logits'].astype(np.float64)
    scale = float(np.sqrt(np.mean((logits64-baseline['logits'].mean(1,keepdims=True))**2)))
    iq = raw[:, 0] + 1j*raw[:, 1]

    features, decisions, flips, packets = [], [], [], []
    for family, strength, relation, transformed, comparator in conditions(iq, registration):
        evaluated = predict(model, iq_tensor(transformed), registration['batch'])
        comparisons = [('clean', baseline, evaluated)]
        if comparator is not None:
            control = evaluated if np.array_equal(comparator, transformed) else predict(
                model, iq_tensor(comparator), registration['batch'])
            comparisons.extend([(relation, control, evaluated), ('control_vs_clean', baseline, control)])
        for reference, clean, changed in comparisons:
            info = dict(fold=fold, seed=seed, family=family, strength=strength, reference=reference)
            metrics, before, after, correct, errors = logit_diagnostics(
                clean['logits'], changed['logits'], labels, receiver_ids, scale)
            decisions.append(dict(**info, arm='FR', **metrics))
            for key in FEATURES:
                features.append(dict(**info, arm='FR', layer=key,
                    **diagnostics(clean[key], changed[key], labels, receiver_ids)))
            reference_correct, perturbed_errors = {'FR':correct}, {'FR':errors}
            for arm in ('H0','LP'):
                historical = old[condition_key(info), arm]
                ids = [(r['rx'], int(r['packet_id']), int(r['tx'])) for r in historical]
                if ids != identities:
                    raise ValueError(f'Packet alignment mismatch: {arm}/{fold}/{seed}/{condition_key(info)}')
                margins = np.array([float(row['clean_margin']) for row in historical])
                if not np.isfinite(margins).all() or np.any(margins==0):
                    raise ValueError('Archived ties need direct logits to recover clean correctness')
                if any(row['perturbed_error'] not in ('True','False') for row in historical):
                    raise ValueError('Invalid archived packet error flag')
                reference_correct[arm] = margins > 0
                perturbed_errors[arm] = np.array([r['perturbed_error']=='True' for r in historical])
            for a, b in PAIRS:
                common = reference_correct[a] & reference_correct[b]
                size = int(common.sum())
                for arm in (a,b):
                    count = int(perturbed_errors[arm][common].sum())
                    flips.append(dict(**info, pair=f'{a}/{b}', arm=arm, common_clean_correct=size,
                                      common_correct_flips=count, common_correct_flip_fraction=count/size if size else None))
            for index, (rx, packet, tx) in enumerate(identities):
                packets.append(dict(**info, arm='FR', rx=rx, packet_id=packet, tx=tx,
                    clean_margin=float(before[index]), perturbed_margin=float(after[index]), normalization_scale=scale,
                    reference_correct=bool(correct[index]), perturbed_error=bool(errors[index])))
    packet_csv = destination.with_name(destination.stem+'_packets.csv')
    csv_write(packet_csv, packets)
    result = dict(binding=binding, features=features, decisions=decisions, flips=flips,
                  packet_csv_sha256=sha(packet_csv))
    write(destination, result)
    print(f'S48-B f{fold}/s{seed}: {len(decisions)} frozen comparisons complete', flush=True)
    return result


def write_tables(registration, fit_results):
    features = read_csv(HERE/'S48A_FEATURES.csv')
    decisions = read_csv(HERE/'S48A_DECISIONS.csv')
    flips = []
    for fit in fit_results:
        features.extend(fit['features'])
        for record in fit['decisions']:
            # Historical common-correct columns refer to the H0/LP pair.
            # All three pair denominators are reported explicitly in a separate table.
            decisions.append({key:record.get(key) for key in decisions[0]})
        flips.extend(fit['flips'])
    geometry = defaultdict(dict)
    for row in features:
        if row['layer'] not in FEATURES:
            continue
        key = (int(row['fold']), int(row['seed']), *condition_key(row), row['layer'])
        geometry[key][row['arm']] = {field:float(row[field]) for field in ('D','B_clean')}
    decompositions = []
    for key, values in geometry.items():
        if set(values) != set(ARMS):
            raise ValueError(f'Incomplete geometry: {key}')
        fold, seed, family, strength, reference, layer = key
        for a, b in PAIRS:
            total, drift, separation = decomposition(values[a], values[b], registration['log_ratio_floor'])
            decompositions.append(dict(fold=fold, seed=seed, family=family, strength=strength,
                reference=reference,layer=layer,pair=f'{a}/{b}',log_ratio_advantage=total,
                log_drift_contribution=drift,log_separation_contribution=separation))
    rows = {'FEATURES':features, 'DECISIONS':decisions, 'PAIR_FLIPS':flips, 'DECOMPOSITION':decompositions}
    for name, table in rows.items():
        csv_write(HERE/f'S48B_{name}.csv',table)
    return {name:len(table) for name,table in rows.items()}


def main():
    registration, seal, binding = load_inputs()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)
    WORK.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2):
        fit_results = [run_fit(fold,seed,registration,seal,binding) for fold,seed in JOBS]
    rows = write_tables(registration, fit_results)
    write(HERE/'S48B_EXECUTION.json', dict(status='COMPLETE',binding=binding,source_packets=500,
        target_reads=0,new_fits=0,arms=list(ARMS),paired_fit_count=6,rows=rows,
        new_packet_margin_sha256={f'f{fold}_s{seed}_packets.csv':fit['packet_csv_sha256']
            for (fold,seed),fit in zip(JOBS,fit_results)}))


if __name__=='__main__':
    main()
