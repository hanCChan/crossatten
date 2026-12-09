"""Frozen, source-only OSU baseline fits for the S50/S51 Ma protocol.

Targets are deliberately inaccessible to the fit path.  Evaluation is a
separate phase and requires a complete seal for all twelve pre-registered fits.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from torch.nn import functional as F

from audit_common import HERE, ROOT, EXEC, EVIDENCE, RESULTS, digest, read, write, write_csv, atomic_torch, cpu_state, now
from shen_tifs22_native import Extractor, KerasRMSprop, cis, triplet_indices, triplet_loss
from lora_supplement_models import FederatedCentral, fed_augment, fed_cis, fed_loss

sys.path.insert(0, str(ROOT / 'research/s53_shen_tifs2022'))
import baseline_models


S50_DIR = ROOT / 'research/s50_osu_ma'
S50_REG = S50_DIR / 'S50_REGISTRATION.json'
S50_FREEZE = S50_DIR / 'S50_PACKET_FREEZE.json'
S50_AUTH = Path('D:/crossatten/.execution-s50/S50_AUTHOR_AUTHORIZATION.json')
S50_DATA = Path('D:/crossatten/.execution-s50')
S51_SEAL = ROOT / 'research/s51_physics/results/final/S51_C_CHECKPOINT_SEAL.json'
S52_FREEZE = ROOT / 'research/s52_balance/results/S52_FINAL_FREEZE.json'
S52_VERIFY = ROOT / 'research/s52_balance/results/S52_VERIFICATION.json'
REG = EVIDENCE / 'OSU_EXTERNAL_BASELINE_REGISTRATION_v2.json'
RUNS = EXEC / 'osu_external_baselines' / 'runs'
FIT_SEAL = EXEC / 'osu_external_baselines' / 'ALL_FITS_SEAL.json'
STATUS = EXEC / 'osu_external_baselines' / 'STATUS.json'
METHODS = (
    'Shen-TIFS22-Triplet-CIS',
    'FAN',
    'IB-RFF',
    'Federated-Centralized-Contrastive',
)
SEED_LABELS = (5101, 5102, 5103)
LOCATION_NAMES = {'location1': 'indoor', 'location2': 'outdoor', 'location3': 'office'}
S50_ZIP = Path('D:/crossatten/outputs/S50_OSU_MA_RESULTS.zip')
S51_ZIP = Path('D:/crossatten/outputs/S51_C_RESULTS.zip')
S50_PRED_ENTRY = 'results/S50_DIAGNOSTIC_PREDICTIONS.csv'
S51_PRED_ENTRY = 'research/s51_physics/results/final/S51_C_PREDICTIONS.csv'


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def state_sha(model) -> str:
    h = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        h.update(key.encode('utf-8'))
        h.update(str(value.dtype).encode('ascii'))
        h.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def setup(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def build_model(method: str, seed: int):
    if method == 'Shen-TIFS22-Triplet-CIS':
        return Extractor(seed)
    if method in ('FAN', 'IB-RFF'):
        return baseline_models.build('FAN-stage1', seed)
    if method == 'Federated-Centralized-Contrastive':
        torch.manual_seed(seed)
        return FederatedCentral()
    raise ValueError(method)


def jobs_and_recipe(seed_map: dict[int, int]) -> list[dict]:
    result = []
    for method in METHODS:
        for label in SEED_LABELS:
            seed = seed_map[label]
            common = dict(id=f'OSU_{method.replace("-", "_")}_s{label}', dataset='OSU_Ma_10class',
                          method=method, seed_label=label, seed=seed, train_packets=4000,
                          validation_packets=400, target_packets_per_location=400, classes=10,
                          locations=['indoor', 'outdoor', 'office'])
            if method == 'Shen-TIFS22-Triplet-CIS':
                common.update(dict(method_family_id='shen_tifs22_triplet', batch=32,
                                   epoch_limit=1000, patience=20, updates_per_epoch=125,
                                   optimizer='official TensorFlow 2.6 RMSprop semantics', lr=.001,
                                   objective='native margin triplet loss (0.1) on native CIS embeddings',
                                   preprocessing='native 256-point boxcar CIS; one fixed source-only AWGN realization uniformly 20–79 dB; source validation triplets fixed by seed',
                                   classifier='15-nearest-neighbor on selected checkpoint source-train clean embeddings',
                                   target_selection='none'))
            elif method in ('FAN', 'IB-RFF'):
                common.update(dict(method_family_id='ibrff_tifs2026', batch=128,
                                   epoch_limit=200, patience=10, minimum_epochs_before_stop=40,
                                   scheduler_warmup_epochs=30, updates_per_epoch=32,
                                   optimizer='Adam', lr=.001, weight_decay=0.,
                                   scheduler='ReduceLROnPlateau factor=0.1 patience=5 min_lr=1e-6 after 30 warmup epochs',
                                   preprocessing='audited official FAN LoRa adapter; per-packet RMS normalization',
                                   objective='cross-entropy' if method == 'FAN' else 'cross-entropy + 0.004 * official HSIC(sigma=5)',
                                   initialization='from scratch' if method == 'FAN' else 'same-seed sealed FAN source checkpoint',
                                   target_selection='none'))
            else:
                common.update(dict(method_family_id='federated_contrastive', batch=128,
                                   epoch_limit_per_stage=1000, patience_per_stage=20,
                                   updates_per_epoch=32, optimizer='Adam; contrastive lr=0.0003, fine-tune lr=0.001',
                                   scheduler='ReduceLROnPlateau factor=0.1 patience=10 min_lr=1e-6',
                                   preprocessing='audited centralized single-source adapter; same-packet independent native channel/AWGN views',
                                   objective='official NT-Xent temperature=0.05, then source-label cross-entropy',
                                   target_selection='none'))
            setup(seed)
            model = build_model(method, seed)
            common['parameters'] = sum(p.numel() for p in model.parameters())
            common['seeded_initial_state_sha256'] = state_sha(model)
            common['precision'] = 'FP32; TF32 disabled; deterministic algorithms warn-only'
            result.append(common)
            del model
    return result


def method_code_files() -> list[Path]:
    return [
        Path(__file__).resolve(),
        ROOT / 'research/s65_external_audit/audit_common.py',
        ROOT / 'research/s65_external_audit/shen_tifs22_native.py',
        ROOT / 'research/s65_external_audit/train.py',
        ROOT / 'research/s65_external_audit/data.py',
        ROOT / 'research/s65_external_audit/lora_supplement_models.py',
        ROOT / 'research/s53_shen_tifs2022/baseline_models.py',
        ROOT / 'research/s42_lora_baselines/siamese.py',
        ROOT / 'research/s51_physics/physical.py',
        ROOT / 'research/s50_osu_ma/run_experiment.py',
        ROOT / 'research/s60_external/external.py',
        ROOT / 'research/s60_external/S60A_PROTOCOL.zh-CN.md',
        ROOT / 'research/s60_external/evidence/S60A_REGISTRATION.json',
        ROOT / 'research/s60_external/evidence/S60A_SOURCE_DECISION.json',
        ROOT / 'research/s60_external/evidence/S60A_MATRIX.csv',
        ROOT / 'research/s65_external_audit/evidence/LORA_SUPPLEMENT_IMPLEMENTATION_CHECK.json',
        ROOT / '24-lora-external-audit/UPSTREAM.json',
        ROOT / '24-lora-external-audit/phase2/models.py',
        S50_REG, S50_FREEZE, S50_DIR / 'S50_TRAIN_PACKETS.csv', S50_DIR / 'S50_VALIDATION_PACKETS.csv',
    ]


def verify_reference_s60() -> dict:
    reg = read(ROOT / 'research/s60_external/evidence/S60A_REGISTRATION.json')
    if reg.get('status') != 'FROZEN_AUTHORIZED':
        raise PermissionError('The audited S60 FAN/IB registration is not frozen')
    checked = 0
    for path, expected in reg['code_sha256'].items():
        if digest(Path(path)) != expected:
            raise PermissionError(f'S60 scientific dependency changed: {path}')
        checked += 1
    return dict(registration_sha256=digest(ROOT / 'research/s60_external/evidence/S60A_REGISTRATION.json'),
                code_files_checked=checked,
                source_decision_sha256=digest(ROOT / 'research/s60_external/evidence/S60A_SOURCE_DECISION.json'))


def verify_source_bundle(load_arrays: bool = True) -> dict:
    registration = read(S50_REG)
    freeze = read(S50_FREEZE)
    auth = read(S50_AUTH)
    if registration['status'] != 'READY_FOR_AUTHOR' or not auth.get('author_confirmed'):
        raise PermissionError('S50 author-confirmed protocol is required')
    if auth.get('registration_sha256') != digest(S50_REG):
        raise PermissionError('S50 authorization does not bind to the current registration')
    if registration['cohort_sha256'] != digest(S50_FREEZE):
        raise ValueError('S50 packet freeze changed')
    seed_map = {int(j['seed_label']): int(j['seed']) for j in registration['jobs'] if j['arm'] == 'HStem-MHA'}
    if set(seed_map) != set(SEED_LABELS):
        raise ValueError('S50 seed cohort differs from the declared three seeds')
    source_checks = {}
    for role in ('train', 'validation'):
        entry = freeze['packet_arrays'][role]
        array_path = S50_DATA / 'source' / entry['filename']
        ledger_path = S50_DIR / entry['ledger']
        if digest(array_path) != entry['sha256'] or digest(ledger_path) != entry['ledger_sha256']:
            raise ValueError(f'Frozen S50 source asset changed: {role}')
        with ledger_path.open(encoding='utf-8-sig', newline='') as handle:
            ledger = list(csv.DictReader(handle))
        if len(ledger) != entry['packets'] or len({row['iq_sha256'] for row in ledger}) != len(ledger):
            raise ValueError(f'Invalid S50 source packet ledger: {role}')
        source_checks[role] = dict(packets=len(ledger), array_sha256=entry['sha256'],
                                   ledger_sha256=entry['ledger_sha256'], unique_packet_hashes=True)
    train_ledger = S50_DIR / freeze['packet_arrays']['train']['ledger']
    valid_ledger = S50_DIR / freeze['packet_arrays']['validation']['ledger']
    with train_ledger.open(encoding='utf-8-sig', newline='') as handle:
        train_ids = {row['iq_sha256'] for row in csv.DictReader(handle)}
    with valid_ledger.open(encoding='utf-8-sig', newline='') as handle:
        valid_ids = {row['iq_sha256'] for row in csv.DictReader(handle)}
    if train_ids & valid_ids:
        raise ValueError('Source train/validation packet hashes overlap')
    if load_arrays:
        for role, expected, per_class in (('train', 4000, 400), ('validation', 400, 40)):
            path = S50_DATA / 'source' / freeze['packet_arrays'][role]['filename']
            with np.load(path, allow_pickle=False) as archive:
                x, y = archive['x'], archive['y']
            if x.shape != (expected, 2, 8192) or x.dtype != np.float32 or y.shape != (expected,) or y.dtype != np.int64:
                raise ValueError(f'Malformed frozen source array: {role}')
            if not np.isfinite(x).all() or not np.array_equal(np.bincount(y, minlength=10), np.full(10, per_class)):
                raise ValueError(f'Unexpected source packet class balance: {role}')
    target_freeze = {role: dict(packets=entry['packets'], array_sha256=entry['sha256'], ledger_sha256=entry['ledger_sha256'])
                     for role, entry in freeze['packet_arrays'].items() if role.startswith('location')}
    if set(target_freeze) != {'location1', 'location2', 'location3'} or any(v['packets'] != 400 for v in target_freeze.values()):
        raise ValueError('Frozen target split is not the fixed 3 x 400 protocol')
    return dict(seed_map=seed_map, registration_sha256=digest(S50_REG), freeze_sha256=digest(S50_FREEZE),
                authorization_sha256=digest(S50_AUTH), source=source_checks, train_validation_packet_overlap=0,
                target_metadata_only=target_freeze, raw_IQ_in_repository=False)


def register() -> dict:
    if REG.exists():
        verify_registration()
        return read(REG)
    bundle = verify_source_bundle(load_arrays=True)
    s60 = verify_reference_s60()
    implementation_check = ROOT / 'research/s65_external_audit/evidence/LORA_SUPPLEMENT_IMPLEMENTATION_CHECK.json'
    implementation = read(implementation_check)
    if implementation.get('status') != 'PASS':
        raise PermissionError('Federated centralized implementation check did not pass')
    recorded_impl_hash = implementation.get('code_sha256', {}).get(str(ROOT / 'research/s65_external_audit/lora_supplement_models.py'))
    if recorded_impl_hash != digest(ROOT / 'research/s65_external_audit/lora_supplement_models.py'):
        raise PermissionError('Federated source adapter differs from its passing engineering check')
    files = method_code_files()
    code = {p.resolve().as_posix(): digest(p) for p in files}
    jobs = jobs_and_recipe(bundle['seed_map'])
    plan = dict(
        status='FROZEN_AUTHORIZED', registered_at=now(),
        authority='User instruction in this session: continue OSU external baselines on the fixed S50/S51 Ma protocol; execute the four predeclared methods, three seeds each.',
        objective='Add Triplet-CIS, FAN, IB-RFF, and Federated-Centralized-Contrastive to the existing Ma protocol. No published target-accuracy gate and no target-guided tuning.',
        dataset='OSU LoRa, one B210 receiver, Device1–10, indoor/outdoor/office target locations',
        protocol=dict(train_packets=4000, source_validation_packets=400, target_packets_per_location=400,
                      seeds=list(SEED_LABELS), source_labels='0..9, 400 train and 40 validation packets per class',
                      target_labels='0..9, 40 packets per class per location',
                      source_train_validation_packet_overlap=0,
                      target_policy='Target packet arrays and target labels are unavailable to registration and fit functions. Read once after all 12 fits pass artifact/hash verification.'),
        source_bundle=bundle,
        existing_comparators=dict(S50_Ma_authorized=True, S51_C_A2_reuse_only=True,
                                  S52_selected_strategy='A2', S52_new_final_fits=0,
                                  S51_checkpoint_seal_sha256=digest(S51_SEAL),
                                  S52_final_freeze_sha256=digest(S52_FREEZE),
                                  S52_verification_sha256=digest(S52_VERIFY)),
        external_method_configurations=4,
        independent_new_paper_families=3,
        family_count_note='FAN and IB-RFF are separate method configurations from one IB-RFF paper family; counts are not conflated.',
        reference_audits=dict(S60_FAN_IB=s60,
                              S65_Federated_implementation_check_sha256=digest(implementation_check),
                              Triplet_native_code_sha256=digest(ROOT / 'research/s65_external_audit/shen_tifs22_native.py')),
        jobs=jobs, fit_count=len(jobs), total_maximum_updates=sum(
            j.get('epoch_limit', j.get('epoch_limit_per_stage', 0)) * j['updates_per_epoch'] * (2 if j['method'] == 'Federated-Centralized-Contrastive' else 1)
            for j in jobs),
        training_order='Triplet-CIS all seeds, FAN all seeds, paired IB-RFF seeds, Federated centralized contrastive all seeds. Each IB-RFF fit loads its same-seed sealed FAN checkpoint.',
        selection='Native source-only validation objective and predeclared source patience/scheduler; no target metrics, test labels, or paper score used.',
        code_sha256=code,
        source_arrays_sha256={k:v['array_sha256'] for k,v in bundle['source'].items()},
        target_array_sha256={k:v['array_sha256'] for k,v in bundle['target_metadata_only'].items()},
        precision='FP32, TF32 disabled; deterministic algorithms warn-only; single RTX 4060 Laptop GPU',
        no_raw_IQ_or_target_checkpoint_upload=True,
    )
    write(REG, plan)
    return plan


def verify_registration() -> dict:
    if not REG.is_file():
        raise PermissionError('Run register after completing preflight')
    plan = read(REG)
    if plan.get('status') != 'FROZEN_AUTHORIZED':
        raise PermissionError('OSU baseline registration is not frozen')
    for path, expected in plan['code_sha256'].items():
        if digest(Path(path)) != expected:
            raise PermissionError(f'Registered scientific code changed: {path}')
    current = verify_source_bundle(load_arrays=False)
    if current['source'] != plan['source_bundle']['source'] or current['registration_sha256'] != plan['source_bundle']['registration_sha256'] or current['freeze_sha256'] != plan['source_bundle']['freeze_sha256'] or current['authorization_sha256'] != plan['source_bundle']['authorization_sha256'] or current['target_metadata_only'] != plan['source_bundle']['target_metadata_only'] or current['train_validation_packet_overlap'] != plan['source_bundle']['train_validation_packet_overlap']:
        raise PermissionError('Frozen source cohort differs from the registered OSU baseline plan')
    if {str(k): v for k, v in current['seed_map'].items()} != plan['source_bundle']['seed_map']:
        raise PermissionError('Frozen source seed cohort differs from registration')
    verify_reference_s60()
    return plan


def source_arrays(device='cuda') -> dict:
    freeze = read(S50_FREEZE)
    result = {}
    for role in ('train', 'validation'):
        path = S50_DATA / 'source' / freeze['packet_arrays'][role]['filename']
        with np.load(path, allow_pickle=False) as archive:
            x, y = archive['x'].copy(), archive['y'].copy()
        result[role] = dict(x=torch.from_numpy(x).to(device), y=torch.from_numpy(y).to(device), x_numpy=x, y_numpy=y)
    return result


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    matrix = confusion_matrix(y, pred, labels=np.arange(10))
    recall = np.divide(matrix.diagonal(), matrix.sum(1), out=np.zeros(10), where=matrix.sum(1) > 0)
    return dict(packets=len(y), accuracy_pct=100 * float(np.mean(y == pred)),
                macro_f1_pct=100 * float(f1_score(y, pred, labels=np.arange(10), average='macro', zero_division=0)),
                dominant_prediction_fraction=float(np.bincount(pred, minlength=10).max() / len(pred)),
                minimum_class_recall=float(recall.min()), confusion=matrix.tolist())


def save_source_result(folder: Path, job: dict, model, history: list, validation_pred: np.ndarray,
                       train_pred: np.ndarray, validation_y: np.ndarray, train_y: np.ndarray,
                       extra_artifacts: list[Path] | None = None, extra: dict | None = None) -> dict:
    atomic_torch(folder / 'model.pt', cpu_state(model))
    with (folder / 'source_predictions.npz').open('wb') as handle:
        np.savez_compressed(handle, validation_y=validation_y, validation_pred=validation_pred,
                             train_y=train_y, train_pred=train_pred)
    write_csv(folder / 'history.csv', history)
    config = dict(job=job, registration_sha256=digest(REG), torch=str(torch.__version__),
                  cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0), target_access=False)
    write(folder / 'config.json', config)
    artifacts = [folder / x for x in ('model.pt', 'history.csv', 'source_predictions.npz', 'config.json')]
    artifacts += extra_artifacts or []
    result = dict(status='COMPLETE', job=job, registration_sha256=digest(REG),
                  epochs_completed=len(history), selected_epoch=extra.pop('selected_epoch', None) if extra else None,
                  actual_updates=sum(int(row.get('updates_this_epoch', 0)) for row in history),
                  training=metrics(train_y, train_pred), validation=metrics(validation_y, validation_pred),
                  no_target_access=True, artifacts={p.name: digest(p) for p in artifacts}, **(extra or {}))
    write(folder / 'result.json', result)
    return result


def verify_fit(job: dict) -> dict:
    folder = RUNS / job['id']
    result = read(folder / 'result.json')
    if result.get('status') != 'COMPLETE' or result.get('job') != job or result.get('registration_sha256') != digest(REG):
        raise ValueError(f'Fit result provenance mismatch: {job["id"]}')
    if result.get('no_target_access') is not True:
        raise ValueError(f'Fit did not preserve source/target isolation: {job["id"]}')
    for name, expected in result['artifacts'].items():
        if digest(folder / name) != expected:
            raise ValueError(f'Sealed fit artifact changed: {job["id"]}/{name}')
    return result


def native_features(x: np.ndarray, seed: int, role_index: int, noisy: bool) -> torch.Tensor:
    rng = np.random.default_rng(seed + 650000 + role_index)
    values = x
    if noisy:
        chunks = []
        for block in np.array_split(x, max(1, math.ceil(len(x) / 128))):
            z = block[:, 0].astype(np.float64) + 1j * block[:, 1].astype(np.float64)
            snr = rng.uniform(20, 79, len(z))
            scale = np.sqrt(np.mean(np.abs(z) ** 2, axis=1) / (10 ** (snr / 10)) / 2)
            z = z + scale[:, None] * (rng.standard_normal(z.shape) + 1j * rng.standard_normal(z.shape))
            chunks.append(np.stack((z.real, z.imag), 1).astype(np.float32))
        values = np.concatenate(chunks)
    outputs = []
    with torch.inference_mode():
        for block in np.array_split(values, max(1, math.ceil(len(values) / 64))):
            outputs.append(cis(torch.from_numpy(np.ascontiguousarray(block)).cuda()).cpu())
    return torch.cat(outputs).cuda()


def fit_triplet(job: dict, src: dict) -> dict:
    folder = RUNS / job['id']
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'result.json').is_file():
        return verify_fit(job)
    setup(job['seed'])
    model = Extractor(job['seed']).cuda()
    optimizer = KerasRMSprop(model.parameters(), lr=.001)
    rng = np.random.default_rng(job['seed'] + 653000)
    train_clean = native_features(src['train']['x_numpy'], job['seed'], 0, False)
    train_noisy = native_features(src['train']['x_numpy'], job['seed'], 0, True)
    valid_clean = native_features(src['validation']['x_numpy'], job['seed'], 1, False)
    valid_noisy = native_features(src['validation']['x_numpy'], job['seed'], 1, True)
    train_y_np, valid_y_np = src['train']['y_numpy'], src['validation']['y_numpy']
    train_y, valid_y = src['train']['y'], src['validation']['y']
    valid_rng = np.random.default_rng(job['seed'] + 654000)
    val_triplets = [triplet_indices(valid_y_np, valid_rng, 32) for _ in range(len(valid_y_np) // 32)]
    best, best_loss, best_epoch, history = None, float('inf'), 0, []
    order_rng = rng.bit_generator.state
    resume = folder / 'resume.pt'
    if resume.is_file():
        snap = torch.load(resume, map_location='cpu', weights_only=True)
        if snap['config'] != dict(job=job, registration_sha256=digest(REG)):
            raise ValueError('Triplet resume configuration differs from registration')
        model.load_state_dict(snap['model']); optimizer.load_state_dict(snap['optimizer'])
        rng.bit_generator.state = snap['numpy_rng']; history = snap['history']
        best, best_loss, best_epoch = snap['best'], snap['best_loss'], snap['best_epoch']
        torch.set_rng_state(snap['torch_cpu']); torch.cuda.set_rng_state_all(snap['torch_cuda'])
        del snap
    for epoch in range(len(history) + 1, job['epoch_limit'] + 1):
        if epoch > 1 and epoch - 1 - best_epoch >= job['patience']:
            break
        started = time.perf_counter(); model.train(); losses = []
        for _ in range(job['updates_per_epoch']):
            a, p, n = triplet_indices(train_y_np, rng, job['batch'])
            ids = np.concatenate((a, p, n))
            embedding = model(train_noisy[torch.as_tensor(ids, device='cuda')])
            loss = triplet_loss(*embedding.chunk(3))
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite native triplet objective')
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.inference_mode():
            val_loss = float(np.mean([float(triplet_loss(*model(valid_noisy[torch.as_tensor(np.concatenate(t), device='cuda')]).chunk(3))) for t in val_triplets]))
        if val_loss < best_loss:
            best, best_loss, best_epoch = cpu_state(model), val_loss, epoch
        history.append(dict(epoch=epoch, updates_this_epoch=job['updates_per_epoch'], training_objective=float(np.mean(losses)),
                            source_validation_triplet_loss=val_loss, selected_epoch_so_far=best_epoch,
                            learning_rate=optimizer.param_groups[0]['lr'], epoch_wall_seconds=time.perf_counter()-started, time=now()))
        atomic_torch(resume, dict(config=dict(job=job, registration_sha256=digest(REG)), model=cpu_state(model),
                                  optimizer=optimizer.state_dict(), numpy_rng=rng.bit_generator.state, history=history,
                                  best=best, best_loss=best_loss, best_epoch=best_epoch,
                                  torch_cpu=torch.get_rng_state(), torch_cuda=torch.cuda.get_rng_state_all()))
        write_csv(folder / 'history.csv', history)
        write(STATUS, dict(time=now(), phase='SOURCE_FIT', method=job['method'], seed=job['seed_label'], epoch=epoch,
                           maximum_epochs=job['epoch_limit'], best_epoch=best_epoch, source_val_loss=val_loss, target_access=False))
        if epoch == 1 or epoch % 10 == 0:
            print(now(), job['id'], epoch, '/', job['epoch_limit'], 'source-triplet-loss', round(val_loss, 6), flush=True)
    model.load_state_dict(best)
    model.eval()
    with torch.inference_mode():
        train_bank = torch.cat([model(x).cpu() for x in train_clean.split(128)]).numpy()
        val_features = torch.cat([model(x).cpu() for x in valid_clean.split(128)]).numpy()
    knn = KNeighborsClassifier(n_neighbors=15, metric='euclidean', n_jobs=2).fit(train_bank, train_y_np)
    train_pred = knn.predict(train_bank).astype(np.int64); valid_pred = knn.predict(val_features).astype(np.int64)
    bank_path = folder / 'source_knn.npz'
    with bank_path.open('wb') as handle:
        np.savez_compressed(handle, features=train_bank.astype(np.float32), labels=train_y_np)
    result = save_source_result(folder, job, model, history, valid_pred, train_pred, valid_y_np, train_y_np,
                                extra_artifacts=[bank_path], extra=dict(selected_epoch=best_epoch,
                                selected_source_validation_triplet_loss=best_loss,
                                stop_reason='NATIVE_PATIENCE' if len(history) < job['epoch_limit'] else 'NATIVE_MAXIMUM',
                                classifier='15NN', source_only_AWGN='uniform 20–79 dB, fixed per seed and role'))
    del model, optimizer, train_clean, train_noisy, valid_clean, valid_noisy
    torch.cuda.empty_cache()
    print(now(), 'SOURCE_FIT_COMPLETE', job['id'], 'source_val_acc', result['validation']['accuracy_pct'], flush=True)
    return result


def classify_forward(model, method: str, x):
    adapter_method = 'FAN-stage1' if method in ('FAN', 'IB-RFF') else method
    if method in ('FAN', 'IB-RFF'):
        hidden, scores = model(baseline_models.normalize(x))
        return scores, hidden
    scores = model(x)
    return scores, None


def fit_fan_or_ib(job: dict, src: dict) -> dict:
    folder = RUNS / job['id']; folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'result.json').is_file():
        return verify_fit(job)
    setup(job['seed']); model = baseline_models.build('FAN-stage1', job['seed']).cuda()
    initial_fan_sha = None
    if job['method'] == 'IB-RFF':
        fan_job = next(j for j in read(REG)['jobs'] if j['method'] == 'FAN' and j['seed_label'] == job['seed_label'])
        fan_result = verify_fit(fan_job)
        fan_path = RUNS / fan_job['id'] / 'model.pt'
        initial_fan_sha = digest(fan_path)
        model.load_state_dict(torch.load(fan_path, map_location='cpu', weights_only=True))
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=0.)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=.1, patience=5, min_lr=1e-6, threshold=0.)
    order = torch.Generator(device='cuda').manual_seed(job['seed'] + 1)
    train_x, train_y = src['train']['x'], src['train']['y']; valid_x, valid_y = src['validation']['x'], src['validation']['y']
    best, best_ce, best_epoch, history = None, float('inf'), 0, []
    resume = folder / 'resume.pt'; config = dict(job=job, registration_sha256=digest(REG), initial_FAN_checkpoint_sha256=initial_fan_sha)
    if resume.is_file():
        snap = torch.load(resume, map_location='cpu', weights_only=True)
        if snap['config'] != config: raise ValueError('FAN/IB resume configuration differs')
        model.load_state_dict(snap['model']); optimizer.load_state_dict(snap['optimizer']); scheduler.load_state_dict(snap['scheduler'])
        order.set_state(snap['order']); history, best, best_ce, best_epoch = [snap[k] for k in ('history','best','best_ce','best_epoch')]
        torch.set_rng_state(snap['torch_cpu']); torch.cuda.set_rng_state_all(snap['torch_cuda']); del snap
    alpha = .004 if job['method'] == 'IB-RFF' else 0.
    for epoch in range(len(history) + 1, job['epoch_limit'] + 1):
        if epoch > job['minimum_epochs_before_stop'] and epoch - 1 - best_epoch >= job['patience']:
            break
        started = time.perf_counter(); model.train(); values=[]
        for ids in torch.randperm(len(train_y), generator=order, device='cuda').split(job['batch']):
            x, y = train_x[ids], train_y[ids]
            hidden, scores = model(baseline_models.normalize(x))
            loss = F.cross_entropy(scores, y)
            if alpha:
                loss = loss + alpha * baseline_models.s24.hsic(hidden, baseline_models.normalize(x))
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite FAN/IB source objective')
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step(); values.append(float(loss.detach()))
        model.eval()
        with torch.inference_mode():
            logits=[]
            for section in valid_x.split(128): logits.append(model(baseline_models.normalize(section))[1])
            scores = torch.cat(logits); val_ce = float(F.cross_entropy(scores, valid_y))
            val_acc = float((scores.argmax(1) == valid_y).float().mean())
        if val_ce < best_ce: best, best_ce, best_epoch = cpu_state(model), val_ce, epoch
        if epoch > job['scheduler_warmup_epochs']: scheduler.step(val_ce)
        history.append(dict(epoch=epoch, updates_this_epoch=job['updates_per_epoch'], training_objective=float(np.mean(values)),
                            source_validation_CE=val_ce, source_validation_accuracy_pct=100*val_acc,
                            selected_epoch_so_far=best_epoch, learning_rate=optimizer.param_groups[0]['lr'],
                            epoch_wall_seconds=time.perf_counter()-started, time=now()))
        atomic_torch(resume, dict(config=config, model=cpu_state(model), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                                  order=order.get_state(), history=history, best=best, best_ce=best_ce, best_epoch=best_epoch,
                                  torch_cpu=torch.get_rng_state(), torch_cuda=torch.cuda.get_rng_state_all()))
        write_csv(folder / 'history.csv', history)
        write(STATUS, dict(time=now(), phase='SOURCE_FIT', method=job['method'], seed=job['seed_label'], epoch=epoch,
                           maximum_epochs=job['epoch_limit'], best_epoch=best_epoch, source_val_CE=val_ce, target_access=False))
        if epoch == 1 or epoch % 10 == 0:
            print(now(), job['id'], epoch, '/', job['epoch_limit'], 'source-CE', round(val_ce,6), 'best', best_epoch, flush=True)
    model.load_state_dict(best); model.eval()
    with torch.inference_mode():
        train_pred = torch.cat([classify_forward(model,job['method'],x)[0] for x in train_x.split(128)]).argmax(1).cpu().numpy()
        valid_pred = torch.cat([classify_forward(model,job['method'],x)[0] for x in valid_x.split(128)]).argmax(1).cpu().numpy()
    result = save_source_result(folder, job, model, history, valid_pred, train_pred,
                                src['validation']['y_numpy'], src['train']['y_numpy'],
                                extra=dict(selected_epoch=best_epoch, selected_source_validation_CE=best_ce,
                                           initial_FAN_checkpoint_sha256=initial_fan_sha,
                                           stop_reason='NATIVE_PATIENCE' if len(history) < job['epoch_limit'] else 'NATIVE_MAXIMUM'))
    del model, optimizer, scheduler
    torch.cuda.empty_cache()
    print(now(), 'SOURCE_FIT_COMPLETE', job['id'], 'source_val_acc', result['validation']['accuracy_pct'], flush=True)
    return result


def fit_federated(job: dict, src: dict) -> dict:
    folder = RUNS / job['id']; folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'result.json').is_file(): return verify_fit(job)
    setup(job['seed']); model = FederatedCentral().cuda()
    train_x, train_y = src['train']['x'], src['train']['y']; valid_x, valid_y = src['validation']['x'], src['validation']['y']
    fixed_left, fixed_right = fed_augment(valid_x), fed_augment(valid_x)
    stages = ('contrastive', 'fine_tune'); history=[]; stage_best_epochs={}; resume=folder/'resume.pt'
    config = dict(job=job, registration_sha256=digest(REG), stages=list(stages), target_access=False)
    checkpoint = torch.load(resume, map_location='cpu', weights_only=True) if resume.is_file() else None
    start_stage, start_epoch = 0, 0; best=None; best_loss=float('inf'); best_epoch=0; optimizer_state=scheduler_state=None
    if checkpoint:
        if checkpoint['config'] != config: raise ValueError('Federated resume configuration differs')
        model.load_state_dict(checkpoint['model']); history=checkpoint['history']; start_stage=checkpoint['stage_index']; start_epoch=checkpoint['stage_epoch']
        best=checkpoint['best']; best_loss=checkpoint['best_loss']; best_epoch=checkpoint['best_epoch']
        optimizer_state=checkpoint['optimizer']; scheduler_state=checkpoint['scheduler']
        torch.set_rng_state(checkpoint['torch_cpu']); torch.cuda.set_rng_state_all(checkpoint['torch_cuda'])
        stage_best_epochs=checkpoint.get('stage_best_epochs',{})
        del checkpoint
    for stage_index, stage in enumerate(stages):
        if stage_index < start_stage: continue
        params = model.encoder.parameters() if stage == 'contrastive' else model.parameters()
        lr = .0003 if stage == 'contrastive' else .001
        optimizer = torch.optim.Adam(params, lr=lr, weight_decay=0.)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=.1, patience=10, min_lr=1e-6, threshold=0.)
        if stage_index == start_stage and optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state); scheduler.load_state_dict(scheduler_state)
        else:
            start_epoch=0; best=None; best_loss=float('inf'); best_epoch=0
        for epoch in range(start_epoch + 1, job['epoch_limit_per_stage'] + 1):
            if epoch > 1 and epoch - 1 - best_epoch >= job['patience_per_stage']: break
            started=time.perf_counter(); model.train(); values=[]
            for ids in torch.randperm(len(train_y), device='cuda').split(job['batch']):
                x,y=train_x[ids],train_y[ids]; optimizer.zero_grad(set_to_none=True)
                if stage == 'contrastive':
                    left=model.encoder(fed_cis(fed_augment(x))); right=model.encoder(fed_cis(fed_augment(x)))
                    loss=fed_loss(left,right)
                else:
                    loss=F.cross_entropy(model(fed_augment(x)),y)
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite Federated source objective')
                loss.backward(); optimizer.step(); values.append(float(loss.detach()))
            model.eval()
            with torch.inference_mode():
                losses=[]; correct=0; seen=0
                for begin in range(0,len(valid_y),job['batch']):
                    section=slice(begin,begin+job['batch'])
                    if stage == 'contrastive':
                        left=model.encoder(fed_cis(fixed_left[section])); right=model.encoder(fed_cis(fixed_right[section]))
                        loss=fed_loss(left,right); scores=None
                    else:
                        scores=model(fixed_left[section]); loss=F.cross_entropy(scores,valid_y[section]); correct+=int((scores.argmax(1)==valid_y[section]).sum()); seen+=len(valid_y[section])
                    losses.append((float(loss),len(valid_y[section])))
                val_loss=sum(v*n for v,n in losses)/sum(n for _,n in losses)
                val_acc=100*correct/seen if seen else None
            if val_loss < best_loss: best,best_loss,best_epoch=cpu_state(model),val_loss,epoch
            scheduler.step(val_loss)
            history.append(dict(stage=stage,stage_epoch=epoch,updates_this_epoch=job['updates_per_epoch'],
                                training_objective=float(np.mean(values)),source_validation_objective=val_loss,
                                source_validation_accuracy_pct=val_acc,selected_stage_epoch_so_far=best_epoch,
                                learning_rate=optimizer.param_groups[0]['lr'],epoch_wall_seconds=time.perf_counter()-started,time=now()))
            atomic_torch(resume,dict(config=config,model=cpu_state(model),history=history,stage_index=stage_index,stage_epoch=epoch,
                                     best=best,best_loss=best_loss,best_epoch=best_epoch,optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                                     torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state_all(),stage_best_epochs=stage_best_epochs))
            write_csv(folder/'history.csv',history)
            write(STATUS,dict(time=now(),phase='SOURCE_FIT',method=job['method'],seed=job['seed_label'],stage=stage,epoch=epoch,
                              maximum_epochs=job['epoch_limit_per_stage'],best_epoch=best_epoch,source_val_loss=val_loss,target_access=False))
            if epoch==1 or epoch%10==0: print(now(),job['id'],stage,epoch,'/',job['epoch_limit_per_stage'],'source-loss',round(val_loss,6),'best',best_epoch,flush=True)
        model.load_state_dict(best); stage_best_epochs[stage]=best_epoch
        if stage == 'contrastive': atomic_torch(folder/'stage_contrastive.pt',cpu_state(model))
        if stage_index + 1 < len(stages):
            start_stage=stage_index+1; start_epoch=0; best=None; best_loss=float('inf'); best_epoch=0; optimizer_state=scheduler_state=None
            atomic_torch(resume,dict(config=config,model=cpu_state(model),history=history,stage_index=start_stage,stage_epoch=0,
                                     best=None,best_loss=float('inf'),best_epoch=0,optimizer=None,scheduler=None,
                                     torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state_all(),stage_best_epochs=stage_best_epochs))
    model.eval()
    with torch.inference_mode():
        train_pred=torch.cat([model(x) for x in train_x.split(128)]).argmax(1).cpu().numpy()
        valid_pred=torch.cat([model(x) for x in valid_x.split(128)]).argmax(1).cpu().numpy()
    extra_files=[folder/'stage_contrastive.pt']
    total_epochs=len(history)
    result=save_source_result(folder,job,model,history,valid_pred,train_pred,src['validation']['y_numpy'],src['train']['y_numpy'],
                              extra_artifacts=extra_files,extra=dict(selected_epoch=stage_best_epochs.get('fine_tune'),
                              stage_selected_epochs=stage_best_epochs,selected_source_validation_objective=history[-1]['source_validation_objective'],
                              stop_reason='NATIVE_PATIENCE_OR_MAXIMUM',total_stage_epochs=total_epochs))
    del model,optimizer,scheduler
    torch.cuda.empty_cache()
    print(now(),'SOURCE_FIT_COMPLETE',job['id'],'source_val_acc',result['validation']['accuracy_pct'],flush=True)
    return result


def seal_all_fits() -> dict:
    plan=verify_registration(); rows=[]
    for job in plan['jobs']:
        result=verify_fit(job); rows.append(dict(job_id=job['id'],method=job['method'],seed_label=job['seed_label'],
                                                  result_sha256=digest(RUNS/job['id']/'result.json'),artifacts=result['artifacts']))
    if len(rows)!=12: raise ValueError('Expected exactly twelve registered source fits')
    seal=dict(status='ALL_SOURCE_FITS_SEALED',sealed_at=now(),registration_sha256=digest(REG),fit_count=len(rows),fits=rows,
              target_data_accessed=False,raw_IQ_included=False)
    write(FIT_SEAL,seal)
    write(STATUS,dict(time=now(),phase='ALL_FITS_SEALED',fit_count=len(rows),target_access=False))
    print('All 12 OSU source-only fits sealed. Target evaluation is now unlocked.',flush=True)
    return seal


def fit_all() -> dict:
    plan=verify_registration(); src=source_arrays()
    ordered=sorted(plan['jobs'],key=lambda j:(METHODS.index(j['method']),j['seed_label']))
    for job in ordered:
        write(STATUS,dict(time=now(),phase='SOURCE_FIT_START',method=job['method'],seed=job['seed_label'],target_access=False))
        if job['method']=='Shen-TIFS22-Triplet-CIS': fit_triplet(job,src)
        elif job['method'] in ('FAN','IB-RFF'): fit_fan_or_ib(job,src)
        else: fit_federated(job,src)
        torch.cuda.empty_cache()
    return seal_all_fits()


def normalize_location(value: str) -> str:
    s=value.lower().replace('_','').replace(' ','')
    if 'indoor' in s or 'location1' in s or s=='1': return 'indoor'
    if 'outdoor' in s or 'location2' in s or s=='2': return 'outdoor'
    if 'office' in s or 'location3' in s or s=='3': return 'office'
    raise ValueError(f'Unknown OSU location: {value}')


def historical_rows(zip_path: Path, entry: str, model_name: str, method_name: str) -> list[dict]:
    with zipfile.ZipFile(zip_path) as archive:
        if archive.testzip() is not None: raise ValueError(f'Archive CRC failed: {zip_path}')
        rows=list(csv.DictReader(io.StringIO(archive.read(entry).decode('utf-8-sig'))))
    subset=[r for r in rows if r.get('model')==model_name]
    normalized=[]
    for row in subset:
        normalized.append(dict(method=method_name,method_family_id='ma_siamese' if method_name.startswith('Ma') else 'hstem',
                              seed_label=int(row['seed']),location=normalize_location(row['location']),
                              packet_index=int(row.get('packet_index',row.get('row_index',0))),
                              iq_sha256=row['iq_sha256'],tx=int(row['tx'])-1,pred_tx=int(row['pred_tx'])-1))
    return normalized


def evaluate() -> dict:
    plan=verify_registration()
    if not FIT_SEAL.is_file(): raise PermissionError('All twelve source-only fits must be sealed before target evaluation')
    seal=read(FIT_SEAL)
    if seal.get('status')!='ALL_SOURCE_FITS_SEALED' or seal.get('registration_sha256')!=digest(REG) or seal.get('fit_count')!=12:
        raise PermissionError('OSU source-fit seal is incomplete')
    for job in plan['jobs']: verify_fit(job)
    freeze=read(S50_FREEZE); results=[]
    # Historical comparators are only joined after the complete external-fit seal.
    ma_rows=historical_rows(S50_ZIP,S50_PRED_ENTRY,'Ma-Spec-Siamese','Ma-Spec-Siamese')
    hstem_rows=historical_rows(S51_ZIP,S51_PRED_ENTRY,'HStem-MHA','HStem-A2')
    if len(ma_rows)!=3600 or len(hstem_rows)!=3600: raise ValueError('Historical OSU comparator predictions do not contain 3 seeds x 3 x 400')
    results.extend(ma_rows); results.extend(hstem_rows)
    for location in ('location1','location2','location3'):
        item=freeze['packet_arrays'][location]; data_path=S50_DATA/'target'/item['filename']
        ledger_path=S50_DIR/item['ledger']
        if digest(data_path)!=item['sha256'] or digest(ledger_path)!=item['ledger_sha256']:
            raise ValueError(f'Frozen target array or ledger changed: {location}')
        with np.load(data_path,allow_pickle=False) as archive:
            target_x,target_y=archive['x'].copy(),archive['y'].copy()
        with ledger_path.open(encoding='utf-8-sig',newline='') as handle: ledger=list(csv.DictReader(handle))
        if target_x.shape!=(400,2,8192) or target_y.shape!=(400,) or len(ledger)!=400:
            raise ValueError(f'Invalid frozen target shape: {location}')
        target_hashes=[sha_bytes(np.ascontiguousarray(x,dtype='<f4').tobytes()) for x in target_x]
        ledger_hashes=[row['iq_sha256'] for row in ledger]
        if target_hashes!=ledger_hashes or not np.array_equal(target_y,np.asarray([int(r['zero_based_label']) for r in ledger])):
            raise ValueError(f'Target packet order/labels differ from frozen ledger: {location}')
        x=torch.from_numpy(target_x).cuda()
        for job in plan['jobs']:
            model=build_model(job['method'],job['seed']).cuda()
            state=torch.load(RUNS/job['id']/'model.pt',map_location='cpu',weights_only=True)
            model.load_state_dict(state); model.eval()
            with torch.inference_mode():
                if job['method']=='Shen-TIFS22-Triplet-CIS':
                    features=torch.cat([model(cis(block)) for block in x.split(64)]).cpu().numpy()
                    bank=np.load(RUNS/job['id']/'source_knn.npz',allow_pickle=False)
                    pred=KNeighborsClassifier(n_neighbors=15,metric='euclidean',n_jobs=2).fit(bank['features'],bank['labels']).predict(features)
                elif job['method'] in ('FAN','IB-RFF'):
                    pred=torch.cat([classify_forward(model,job['method'],block)[0] for block in x.split(128)]).argmax(1).cpu().numpy()
                else:
                    pred=torch.cat([model(block) for block in x.split(128)]).argmax(1).cpu().numpy()
            for index,(row,prediction) in enumerate(zip(ledger,pred,strict=True)):
                results.append(dict(method=job['method'],method_family_id=job['method_family_id'],seed_label=job['seed_label'],
                                    location=LOCATION_NAMES[location],packet_index=index,iq_sha256=row['iq_sha256'],
                                    tx=int(row['zero_based_label']),pred_tx=int(prediction)))
            del model,state,pred
            torch.cuda.empty_cache()
        del x,target_x,target_y
    pred_path=RESULTS/'OSU_EXTERNAL_PREDICTIONS.csv'
    write_csv(pred_path,results)
    per_seed=[]
    for method in sorted({r['method'] for r in results}):
        for seed in SEED_LABELS:
            for location in ('indoor','outdoor','office'):
                cell=[r for r in results if r['method']==method and r['seed_label']==seed and r['location']==location]
                if len(cell)!=400: raise ValueError(f'Expected 400 target packets for {method}/{seed}/{location}, got {len(cell)}')
                stat=metrics(np.asarray([r['tx'] for r in cell]),np.asarray([r['pred_tx'] for r in cell]))
                per_seed.append(dict(method=method,seed_label=seed,location=location,**{k:v for k,v in stat.items() if k!='confusion'}))
    summary=[]
    for method in sorted({r['method'] for r in per_seed}):
        cells=[r for r in per_seed if r['method']==method]
        summary.append(dict(method=method,method_family_id=next(r['method_family_id'] for r in results if r['method']==method),
                            equal_location_seed_accuracy_pct=float(np.mean([r['accuracy_pct'] for r in cells])),
                            equal_location_seed_macro_f1_pct=float(np.mean([r['macro_f1_pct'] for r in cells])),
                            seed_accuracy_sd_pp=float(np.std([np.mean([r['accuracy_pct'] for r in cells if r['seed_label']==s]) for s in SEED_LABELS],ddof=1)),
                            target_cells=len(cells),target_packets=len(cells)*400))
    write_csv(RESULTS/'OSU_EXTERNAL_PER_SEED.csv',per_seed)
    write_csv(RESULTS/'OSU_EXTERNAL_SUMMARY.csv',summary)
    write(RESULTS/'OSU_EXTERNAL_EVALUATION_SEAL.json',dict(status='PASS',evaluated_at=now(),registration_sha256=digest(REG),
          all_fit_seal_sha256=digest(FIT_SEAL),target_files={role:dict(array_sha256=freeze['packet_arrays'][role]['sha256'],ledger_sha256=freeze['packet_arrays'][role]['ledger_sha256']) for role in ('location1','location2','location3')},
          prediction_rows=len(results),per_seed_location_cells=len(per_seed),historical_comparators_reused=True,
          no_retraining_or_target_tuning=True,raw_IQ_in_Git=False))
    write(STATUS,dict(time=now(),phase='TARGET_EVALUATION_COMPLETE',prediction_rows=len(results),target_access='one frozen pass after 12-fit seal'))
    return dict(summary=summary,per_seed=per_seed,predictions=len(results))


def smoke() -> None:
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is unavailable')
    torch.set_num_threads(2)
    x=torch.randn(2,2,8192,device='cuda'); y=torch.tensor([0,1],device='cuda')
    reports=[]
    for method in METHODS:
        setup(77000+METHODS.index(method)); model=build_model(method,77000+METHODS.index(method)).cuda(); model.train()
        if method=='Shen-TIFS22-Triplet-CIS':
            triplet_batch=torch.randn(3,2,8192,device='cuda')
            embedding=model(cis(triplet_batch))
            loss=triplet_loss(embedding[:1],embedding[1:2],embedding[2:3])
        elif method in ('FAN','IB-RFF'):
            hidden,logits=model(baseline_models.normalize(x)); loss=F.cross_entropy(logits,y)
            if method=='IB-RFF': loss=loss+.004*baseline_models.s24.hsic(hidden,baseline_models.normalize(x))
        else:
            left=model.encoder(fed_cis(fed_augment(x))); right=model.encoder(fed_cis(fed_augment(x))); loss=fed_loss(left,right)
        loss.backward()
        finite=all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        if not finite: raise FloatingPointError(f'Synthetic smoke gradient failure: {method}')
        reports.append(dict(method=method,parameters=sum(p.numel() for p in model.parameters()),synthetic_loss=float(loss),finite_gradients=bool(finite)))
        del model,loss
        torch.cuda.empty_cache()
    print(json.dumps(dict(status='PASS',synthetic_IQ_only=True,target_access=False,formal_fits=0,methods=reports),indent=2))


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('smoke','register','fit','evaluate'))
    args=parser.parse_args()
    if args.phase=='smoke': smoke()
    elif args.phase=='register':
        plan=register(); print(json.dumps(dict(status=plan['status'],registration=str(REG),fits=plan['fit_count'],maximum_updates=plan['total_maximum_updates']),indent=2))
    elif args.phase=='fit':
        if not REG.exists(): register()
        seal=fit_all(); print(json.dumps(dict(status=seal['status'],fits=seal['fit_count']),indent=2))
    else:
        result=evaluate(); print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
