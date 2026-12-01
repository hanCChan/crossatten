"""Read the registered Shen cache with explicit fold/role and provenance checks."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for folder in ('lib', 'research/s46b_compute_matched_fr', 'research/s48_feature_stability'):
    sys.path.insert(0, str(ROOT / folder))
from xa.data import source_split

HISTORICAL = ROOT / '26-long-patch-control'
PROTOCOL = json.loads((ROOT / 'configs/protocol.json').read_text(encoding='utf-8'))
S26 = json.loads((HISTORICAL / 'registration.json').read_text(encoding='utf-8'))
CACHE = Path('D:/crossatten/stage_1/13-mixer-cfo-mechanisms/cache/shen').resolve()
LP_RUNS = Path('D:/crossatten/worktrees/s26-long-patch-control/26-long-patch-control/runs')
BASE = '80dafc4d3079229c99b1c71bf7df8a4ba199778e'
JOBS = tuple((fold, seed) for fold in (0, 1) for seed in (201, 202, 203))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')
    temporary.replace(path)


def csv_write(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def source_path(fold, rx, role='source_validation'):
    if (fold not in (0, 1) or role not in ('source_train', 'source_validation')
            or rx not in PROTOCOL['folds'][fold]['source']
            or rx in PROTOCOL['confirm_receivers'] + PROTOCOL['blind_receivers_never_open']):
        raise PermissionError(f'Shen source access denied: {fold}/{rx}/{role}')
    folder = (CACHE / rx).resolve()
    if folder != CACHE / rx:
        raise PermissionError('Unexpected cache redirection')
    return folder


def source_ids(fold, rx):
    folder = source_path(fold, rx)
    y = np.load(folder / 'y.npy', allow_pickle=False)
    rows = np.load(folder / 'rows.npy', allow_pickle=False)
    expected = S26['source_caches'][rx]
    if array_sha(y) != expected['selected_labels_sha256'] or array_sha(rows) != expected['selected_rows_sha256']:
        raise ValueError(f'Cache index digest mismatch: {rx}')
    train, validation = source_split(y, rows)
    if len(train) != 1600 or len(validation) != 400 or np.intersect1d(train, validation).size:
        raise ValueError(f'Source partition mismatch: {rx}')
    return y, rows, train, validation


def source_iq(fold, rx, indices, role, expected_digest=None):
    folder = source_path(fold, rx, role)
    _, _, train, validation = source_ids(fold, rx)
    allowed = train if role == 'source_train' else validation
    if not np.isin(indices, allowed).all():
        raise PermissionError('Packet index lies outside requested source partition')
    x = np.load(folder / 'x.npy', mmap_mode='r', allow_pickle=False)
    if x.shape != (2000, 2, 8192) or x.dtype != np.float32:
        raise ValueError(f'Unexpected cache format: {rx}')
    subset = np.ascontiguousarray(x[indices])
    if expected_digest is not None and array_sha(subset) != expected_digest:
        raise ValueError(f'Selected IQ digest mismatch: {rx}')
    return subset


def reference(arm, fold, seed):
    if arm == 'H0':
        entry = next(r for r in S26['references'] if (r['arm'], r['fold'], r['seed']) == (arm, fold, seed))
        return Path(entry['checkpoint']), entry['checkpoint_sha256']
    if arm != 'LP':
        raise ValueError(arm)
    name = f'LP_f{fold}_s{seed}'
    return LP_RUNS / name / 'model.pt', read(HISTORICAL / 'seal.json')['models'][name]['model.pt']
