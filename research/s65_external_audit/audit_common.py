"""S65+: independent evidence; never rewrite an earlier experiment's freeze."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
from hashlib import file_digest, sha256
import csv
import json
import os
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXEC = Path(os.environ.get('CROSSATTEN_S65_EXEC', 'D:/crossatten/.execution-s65plus'))
EVIDENCE = HERE / 'evidence'
RESULTS = HERE / 'results'
RUNS = EXEC / 'runs'
REFERENCES = HERE / 'references'
REGISTRATION = EVIDENCE / 'REGISTRATION_v2.json'
FINAL_CONFIG = ROOT / 'research/s61_convergence/evidence/FINAL_MODEL_CONFIG.json'
AUTHORITY = Path('C:/Users/HanChengcheng/.codex/attachments/21579583-f282-4812-a3a4-cc1819a29917/已粘贴的文本.txt')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    with Path(path).open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and fields is None:
        raise ValueError('Empty tables need an explicit schema')
    fields = fields or list(rows[0])
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def immutable(path, value):
    if Path(path).exists():
        if read(path) != value:
            raise ValueError('Frozen record differs: ' + str(path))
    else:
        write(path, value)


def event(**fields):
    EXEC.mkdir(parents=True, exist_ok=True)
    with (EXEC / 'ACCESS.jsonl').open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(dict(time=now(), **fields), ensure_ascii=False) + '\n')


def status(phase, **fields):
    value = dict(time=now(), phase=phase, pid=os.getpid(), **fields)
    write(EXEC / 'STATUS.json', value)
    write(HERE / 'STATUS.json', value)


def atomic_torch(path, value):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def cpu_state(model):
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def legacy_data():
    original_paths = sys.path[:]
    try:
        sys.path.insert(0, str(ROOT / 'research/s61_convergence'))
        import cohort_data
        return cohort_data
    finally:
        # Historical imports extend sys.path. Keep new reporting/runner imports isolated.
        sys.path[:] = original_paths
