"""Frozen HStem/LP source-validation diagnostics with paired perturbations."""
import argparse
import importlib.util
import math
from pathlib import Path
import numpy as np
from common import HERE, ROOT, PROTOCOL, JOBS, array_sha, csv_write, read, reference, sha, source_ids, source_iq, source_path, write
from cm_lp_fr import archived_build, stable_seed
from perturbations import cfo, iq_imbalance, phase, selective_fir_pair, timing_pair
import torch
from threadpoolctl import threadpool_limits

REG = HERE / 'S48A_FROZEN.json'
FEATURES = ('tokens32x64', 'preMHA32x64', 'prepool32x64', 'pooled64')
_metrics_spec = importlib.util.spec_from_file_location(
    's48_metrics', ROOT / 'research/s48_feature_stability/metrics.py')
_metrics = importlib.util.module_from_spec(_metrics_spec)
_metrics_spec.loader.exec_module(_metrics)
accuracy_drop, balanced_mean, diagnostics = _metrics.accuracy_drop, _metrics.balanced_mean, _metrics.diagnostics


def freeze():
    if REG.exists():
        raise FileExistsError(REG)
    draft_path = ROOT / 'research/s48_feature_stability/study.draft.json'
    draft = read(draft_path)
    fs = float(PROTOCOL['dataset']['fs_hz'])
    if fs != float(PROTOCOL['dataset']['lora_bw_hz']) * 8192 / (8 * 2**PROTOCOL['dataset']['sf']):
        raise ValueError('Shen sampling-rate / chirp-length inconsistency')
    packets, models = [], []
    for fold in (0, 1):
        for receiver_id, rx in enumerate(PROTOCOL['folds'][fold]['source']):
            labels, ids, _, validation = source_ids(fold, rx)
            subset = np.concatenate([validation[labels[validation] == tx][:5] for tx in range(10)])
            if len(subset) != 50:
                raise ValueError(f'Source validation coverage failed: {rx}')
            data = source_iq(fold, rx, subset, 'source_validation')
            packets.append(dict(fold=fold, rx=rx, receiver_id=receiver_id, cache_indices=subset.tolist(),
                                raw_packet_ids=ids[subset].tolist(), labels=labels[subset].tolist(), selected_iq_sha256=array_sha(data)))
    for fold, seed in JOBS:
        for arm in ('H0', 'LP'):
            path, expected = reference(arm, fold, seed)
            if sha(path) != expected:
                raise ValueError(f'Checkpoint digest mismatch: {arm}/{fold}/{seed}')
            models.append(dict(arm=arm, fold=fold, seed=seed, checkpoint=str(path), sha256=expected))
    codes = [Path(__file__), HERE / 'common.py', ROOT / 'research/s48_feature_stability/metrics.py',
             ROOT / 'research/s48_feature_stability/perturbations.py', ROOT / 'configs/protocol.json']
    write(REG, dict(status='FROZEN_SOURCE_VALIDATION_ANALYSIS', date='2026-12-01', study_config=draft,
                    sample_rate_hz=fs, sampling_rate_source='configs/protocol.json (Shen); checked eight chirps per 8192 samples',
                    packet_manifest=packets, checkpoints=models, draft_sha256=sha(draft_path),
                    support=['same 250 source-validation packets per fold across arms/seeds'],
                    batch=32, fft_and_network='CUDA FP32, matmul TF32 off, cuDNN TF32 on',
                    log_ratio_floor=1e-10, log_ratio_undefined='If any D or B is <=1e-10 or nonfinite, all three terms are null.',
                    margin_scale='Per checkpoint RMS of clean logits centered over classes per packet; same positive clean-only divisor for every condition.',
                    flip_rate='Shares clean-correct intersection across both arms; for timing-content comparison shares the content-matched reference intersection.',
                    code_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in codes}))
    print(f'S48-A configuration sealed: 12 checkpoints, 500 source-validation packet IDs, Fs={fs:g} Hz', flush=True)


def conditions(iq, registration):
    draft = registration['study_config']
    fs = registration['sample_rate_hz']
    yield 'CFO', '0', 'raw', cfo(iq, 0, fs), None
    for value in draft['cfo_hz']:
        if value:
            yield 'CFO', str(value), 'raw', cfo(iq, value, fs), None
    yield 'Timing', '0', 'common_content', iq, iq
    for value in draft['timing_samples']:
        if value:
            shifted, control = timing_pair(iq, value)
            yield 'Timing', str(value), 'common_content', shifted, control
    for value in draft['phase_radians']:
        yield 'Phase', str(value), 'raw', phase(iq, value), None
    for value in draft['iq_image_ratios']:
        for angle in (0., np.pi / 2) if value else (0.,):
            yield 'IQ imbalance', f'{value}:{angle}', 'raw', iq_imbalance(iq, value, angle), None
    for value in draft['fir_echo_ratios']:
        for angle in (0., np.pi / 2) if value else (0.,):
            changed, baseline = selective_fir_pair(iq, value, draft['fir_delay_samples'], angle)
            yield 'FIR', f'{value}:{angle}', 'masked_context', changed, baseline


def iq_tensor(iq):
    return np.stack((iq.real, iq.imag), axis=1).astype(np.float32)


@torch.inference_mode()
def predict(model, x, batch, internal=False):
    buffers = {}
    hooks = [
        model.net.embedder.register_forward_hook(lambda m, i, o: buffers.update(tokens32x64=o[0])),
        model.pre_ln.register_forward_hook(lambda m, i, o: buffers.update(preMHA32x64=o)),
        model.net.encoder.final_norm.register_forward_hook(lambda m, i, o: buffers.update(prepool32x64=o)),
        model.net.classifier.register_forward_pre_hook(lambda m, i: buffers.update(pooled64=i[0])),
    ]
    # Full token tensors are retained at the common interfaces. Internal stages
    # provide a separate within-HStem trajectory using channel means.
    if internal:
        tokenizer = model.net.embedder.cnn_stem.tokenize
        for layer, index in enumerate((2, 5, 8), 1):
            hooks.append(tokenizer[index].register_forward_hook(
                lambda m, i, o, key=f'hstem_stage{layer}_channel_mean': buffers.update({key: o.mean(-1)})))
    chunks = {}
    try:
        for start in range(0, len(x), batch):
            buffers.clear()
            logits = model(torch.as_tensor(x[start:start + batch], device='cuda'))
            for key, item in {**buffers, 'logits': logits}.items():
                chunks.setdefault(key, []).append(item.flatten(1).cpu().numpy())
    finally:
        for hook in hooks:
            hook.remove()
    out = {k: np.concatenate(v) for k, v in chunks.items()}
    for key in FEATURES:
        if out[key].shape != (len(x), 64 if key == 'pooled64' else 2048):
            raise ValueError(f'Unexpected feature shape {key} {out[key].shape}')
    if not all(np.isfinite(array).all() for array in out.values()):
        raise ValueError('Nonfinite model output')
    return out


def margin(logits, labels):
    rows = np.arange(len(labels))
    rivals = logits.copy()
    rivals[rows, labels] = -np.inf
    return logits[rows, labels] - rivals.max(1)


def decomposition(h, lp, floor):
    dh, dl, bh, bl = h['D'], lp['D'], h['B_clean'], lp['B_clean']
    if not all(math.isfinite(v) and v > floor for v in (dh, dl, bh, bl)):
        return None, None, None
    total = math.log((dl / bl) / (dh / bh))
    stability, discrimination = math.log(dl / dh), math.log(bh / bl)
    if not math.isclose(total, stability + discrimination, abs_tol=1e-12):
        raise ArithmeticError('Log decomposition identity failed')
    return total, stability, discrimination


def run():
    reg = read(REG)
    for name, digest in reg['code_sha256'].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f'Sealed source differs: {name}')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)
    output = HERE / 'scratch' / 's48a'
    output.mkdir(parents=True, exist_ok=True)
    for fold, seed in JOBS:
        finished = output / f'f{fold}_s{seed}.json'
        if finished.exists():
            if read(finished)['registration_sha256'] != sha(REG):
                raise ValueError('Prior result belongs to another registration')
            continue
        packets = [r for r in reg['packet_manifest'] if r['fold'] == fold]
        raw = np.concatenate([source_iq(fold, r['rx'], np.array(r['cache_indices']), 'source_validation', r['selected_iq_sha256']) for r in packets])
        labels = np.concatenate([r['labels'] for r in packets])
        rx = np.repeat(np.arange(5), 50)
        models = {}
        for item in reg['checkpoints']:
            if (item['fold'], item['seed']) != (fold, seed):
                continue
            checkpoint = item['checkpoint']
            if sha(checkpoint) != item['sha256']:
                raise ValueError(f'Checkpoint digest mismatch: {checkpoint}')
            model = archived_build(item['arm'], stable_seed('P-H5x160', fold, seed)).cuda().eval()
            model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
            models[item['arm']] = model
        with threadpool_limits(limits=2):
            baseline = {arm: predict(model, raw, reg['batch'], arm == 'H0') for arm, model in models.items()}
            scales = {arm: float(np.sqrt(np.mean((o['logits'].astype(np.float64) - o['logits'].mean(1, keepdims=True)) ** 2)))
                      for arm, o in baseline.items()}
            features, paired, decisions, packet_decisions = [], [], [], []
            iq = raw[:, 0] + 1j * raw[:, 1]
            for family, strength, relation, x, comparator in conditions(iq, reg):
                changed = {arm: predict(model, iq_tensor(x), reg['batch'], arm == 'H0') for arm, model in models.items()}
                references = [('clean', baseline)]
                if comparator is not None:
                    if np.array_equal(comparator, x):
                        controls = changed
                    else:
                        controls = {arm: predict(model, iq_tensor(comparator), reg['batch'], arm == 'H0') for arm, model in models.items()}
                    references.extend([(relation, controls), ('control_vs_clean', baseline)])
                for comparison, clean in references:
                    end = controls if comparison == 'control_vs_clean' else changed
                    common = np.logical_and.reduce([o['logits'].argmax(1) == labels for o in clean.values()])
                    geometry = {}
                    for arm, original in clean.items():
                        after = end[arm]
                        record = dict(fold=fold, seed=seed, family=family, strength=strength, reference=comparison, arm=arm)
                        m0, mt = margin(original['logits'], labels), margin(after['logits'], labels)
                        scale = scales[arm]
                        errors = after['logits'].argmax(1) != labels
                        if scale <= 1e-10:
                            raise ValueError('Degenerate clean logit scale')
                        decisions.append(dict(**record, **accuracy_drop(original['logits'], after['logits'], labels, rx),
                            clean_margin=balanced_mean(m0, labels, rx), perturbed_margin=balanced_mean(mt, labels, rx),
                            margin_loss=balanced_mean(m0-mt, labels, rx), clean_logit_rms=scale,
                            normalized_clean_margin=balanced_mean(m0/scale, labels, rx),
                            normalized_perturbed_margin=balanced_mean(mt/scale, labels, rx),
                            normalized_margin_loss=balanced_mean((m0-mt)/scale, labels, rx),
                            common_clean_correct=int(common.sum()), common_correct_flips=int(errors[common].sum()),
                            common_correct_flip_fraction=float(errors[common].mean()) if common.any() else None))
                        for index, (a, b) in enumerate(zip(m0, mt)):
                            packet_decisions.append(dict(**record, rx=packets[index // 50]['rx'], packet_id=packets[index // 50]['raw_packet_ids'][index % 50],
                                tx=int(labels[index]), clean_margin=float(a), perturbed_margin=float(b), normalization_scale=scale,
                                common_correct=bool(common[index]), perturbed_error=bool(errors[index])))
                        geometry[arm] = {}
                        for key in original.keys() - {'logits'}:
                            metric = diagnostics(original[key], after[key], labels, rx)
                            features.append(dict(**record, layer=key, **metric))
                            geometry[arm][key] = metric
                    for key in FEATURES:
                        total, stability, discrimination = decomposition(geometry['H0'][key], geometry['LP'][key], reg['log_ratio_floor'])
                        paired.append(dict(fold=fold, seed=seed, family=family, strength=strength, reference=comparison, layer=key,
                            log_ratio_advantage=total, log_drift_contribution=stability, log_separation_contribution=discrimination))
            csv_write(output / f'f{fold}_s{seed}_packets.csv', packet_decisions)
            write(finished, dict(registration_sha256=sha(REG), features=features, decomposition=paired, decisions=decisions))
            print(f'S48-A fold {fold} seed {seed}: {len(decisions)} paired model/condition rows complete', flush=True)
        del models
        torch.cuda.empty_cache()
    joined = {k: [] for k in ('features', 'decomposition', 'decisions')}
    for fold, seed in JOBS:
        record = read(output / f'f{fold}_s{seed}.json')
        for key in joined:
            joined[key].extend(record[key])
    for key, rows in joined.items():
        csv_write(HERE / f'S48A_{key.upper()}.csv', rows)
    write(HERE / 'S48A_EXECUTION.json', dict(status='COMPLETE', registration_sha256=sha(REG), checkpoints=12,
        fold_seed_pairs=6, unique_source_packets=500, target_reads=0, new_fits=0,
        rows={k: len(v) for k, v in joined.items()},
        packet_margin_files={p.name: sha(p) for p in sorted(output.glob('*_packets.csv'))},
        gpu=torch.cuda.get_device_name(0), torch=torch.__version__))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['freeze', 'run'])
    args = parser.parse_args()
    freeze() if args.action == 'freeze' else run()
