"""Role-isolated source arrays; historical targets need a complete cohort seal."""
from audit_common import *
import numpy as np
import torch
from scipy.signal import resample_poly
from shen_tifs22_native import cis


def prepare_source(job):
    folder = EXEC / 'source' / f"{job['dataset']}_f{job['fold']}_s{job['seed']}"
    path = folder / 'arrays.npz'
    manifest = folder / 'MANIFEST.json'
    if path.exists():
        if digest(path) != read(manifest)['sha256']:
            raise ValueError('Source cache changed')
    else:
        source = legacy_data().source(job['dataset'], job['fold'], job['seed'])
        if np.intersect1d(source['train']['ids'], source['validation']['ids']).size:
            raise ValueError('Source train/validation packet overlap')
        arrays = {}
        for role, block in source.items():
            for key in ('x', 'y', 'ids', 'rx'):
                arrays[role + '_' + key] = np.ascontiguousarray(block[key])
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)
        write(manifest, dict(sha256=digest(path), time=now(), dataset=job['dataset'], fold=job['fold'], seed=job['seed'], train_packets=len(source['train']['y']), validation_packets=len(source['validation']['y']), ids_disjoint=True, source_only=True))
    with np.load(path, allow_pickle=False) as pack:
        result = {role: {key: pack[role+'_'+key].copy() for key in ('x', 'y', 'ids', 'rx')} for role in ('train', 'validation')}
    return result, manifest


def original_awgn(x, rng, low=20, high=79):
    z = x[:, 0].astype(np.float64) + 1j*x[:, 1].astype(np.float64)
    snr = rng.uniform(low, high, len(z))
    scale = np.sqrt(np.mean(np.abs(z)**2, axis=1) / (10**(snr/10)) / 2)
    z += scale[:, None]*(rng.standard_normal(z.shape)+1j*rng.standard_normal(z.shape))
    return np.stack((z.real, z.imag), 1).astype(np.float32)


def source_tensors(job):
    source, manifest = prepare_source(job)
    method = job['method']
    if method == 'Shen-TIFS22-Triplet-CIS':
        folder = manifest.parent
        path = folder / 'native256.npz'
        record = folder / 'NATIVE256.json'
        if not path.exists():
            values = {}
            for index, role in enumerate(('train', 'validation')):
                x = source[role]['x']
                noisy = original_awgn(x, np.random.default_rng(job['seed'] + 650000 + index))
                for suffix, array in [('clean', x), ('noisy', noisy)]:
                    with torch.inference_mode():
                        values[role+'_'+suffix] = np.concatenate([cis(torch.from_numpy(part).cuda()).cpu().numpy() for part in np.array_split(array, max(1, (len(array)+63)//64))])
            np.savez(path, **values)
            write(record, dict(sha256=digest(path), source_sha256=digest(manifest), frontend_sha256=digest(HERE/'shen_tifs22_native.py'), AWGN='one fixed realization uniform20..79dB before CIS, as upstream'))
        stored = read(record)
        if digest(path) != stored['sha256'] or stored['frontend_sha256'] != digest(HERE/'shen_tifs22_native.py'):
            raise ValueError('Native feature cache changed')
        with np.load(path, allow_pickle=False) as pack:
            for role in source:
                source[role]['clean'] = torch.from_numpy(pack[role+'_clean']).cuda()
                source[role]['noisy'] = torch.from_numpy(pack[role+'_noisy']).cuda()
                del source[role]['x']
    elif method == 'Shen-Length-Versatile-CNN':
        # Match original 250kHz sampling without adding devices or spreading factors.
        for role in source:
            source[role]['x'] = torch.from_numpy(resample_poly(source[role]['x'].astype(np.float64), 1, 4, axis=-1).astype(np.float32)).cuda()
    else:
        for role in source:
            source[role]['x'] = torch.from_numpy(source[role]['x']).cuda()
    for role in source:
        source[role]['labels'] = torch.from_numpy(source[role]['y']).cuda()
    return source, manifest
