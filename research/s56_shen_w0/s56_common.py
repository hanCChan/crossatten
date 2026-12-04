"""Isolated S56 bookkeeping, native HStem and full-state recovery helpers."""
from pathlib import Path
from hashlib import sha256,file_digest
from datetime import datetime,timezone,timedelta
import os,sys,json,csv,random

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
EXEC=Path('D:/crossatten/.execution-s56')
PUB=HERE/'evidence'
OUT=HERE/'results'
RUNS=EXEC/'runs'
SEEDS=(201,202,203)
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
for directory in ('lib','13-mixer-cfo-mechanisms','research/s55_wisig_hstem'):
    sys.path.insert(0,str(ROOT/directory))
import torch
import numpy as np
from torch.nn import functional as F
from models import build as native_build
from ema_kernels import make_ema,calibrated_ema_candidate

def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(path):
    with Path(path).open('rb') as f:return file_digest(f,'sha256').hexdigest()
def array_sha(value):return sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8',newline='\n');tmp.replace(path)
def write_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def access(**event):
    EXEC.mkdir(parents=True,exist_ok=True)
    with (EXEC/'ACCESS.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(time=now(),**event))+'\n')
def atomic_torch(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp');torch.save(value,tmp);tmp.replace(path)
def cpu_state(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
def state_sha(model,shared_only=False):
    h=sha256()
    for k,v in model.state_dict().items():
        if shared_only and k.startswith('net.embedder.cnn_stem.tokenize.'):continue
        h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def historical_shared_sha(model):
    # S13 recorded a concatenated-array digest excluding mixers, without key names.
    return array_sha(np.concatenate([v.detach().cpu().numpy().reshape(-1)
        for k,v in model.state_dict().items() if 'blocks.' not in k]))
def data_seed(fold,seed):return int(sha256(f'P-H5x160|{fold}|{seed}'.encode()).hexdigest()[:8],16)
def build(seed):
    model=native_build('A1_mha',seed)
    assert sum(p.numel() for p in model.parameters())==133690
    return model
def setup(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=True)
def rng_state(order):
    n=np.random.get_state()
    return dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),order=order.get_state(),
        python=random.getstate(),numpy=[n[0],n[1].tolist(),n[2],n[3],n[4]])
def restore_rng(state,order):
    torch.set_rng_state(state['cpu']);torch.cuda.set_rng_state_all(state['cuda']);order.set_state(state['order'])
    random.setstate(state['python']);n=state['numpy'];np.random.set_state((n[0],np.asarray(n[1],dtype=np.uint32),*n[2:]))
def exclusive():
    from contextlib import contextmanager
    @contextmanager
    def acquire():
        EXEC.mkdir(parents=True,exist_ok=True)
        with (EXEC/'runner.lock').open('a+b') as f:
            if f.seek(0,2)==0:f.write(b'0');f.flush()
            f.seek(0)
            if os.name=='nt':
                import msvcrt;msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl;fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            yield
    return acquire()
