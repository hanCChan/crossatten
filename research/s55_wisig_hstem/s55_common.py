"""S55 bookkeeping and full-epoch recovery; no dataset or model imports."""
from pathlib import Path
from hashlib import file_digest,sha256
from datetime import datetime,timezone,timedelta
import csv,json,os,random

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
EXEC=Path('D:/crossatten/.execution-s55')
PUB=HERE/'evidence'
RUNS=EXEC/'runs'
SEEDS=(7101,7102,7103)
METHODS=('HStem-MHA','CM-LP-FR-MHA','Long-Patch-MHA')

def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')

def digest(path):
    with Path(path).open('rb') as f:return file_digest(f,'sha256').hexdigest()

def semantic(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
    temp.replace(path)

def write_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)

def access(**event):
    EXEC.mkdir(parents=True,exist_ok=True)
    with (EXEC/'ACCESS.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps(dict(time=now(),**event))+'\n')

def atomic_torch(path,value):
    import torch
    path=Path(path);temp=path.with_name(path.name+'.tmp');torch.save(value,temp);temp.replace(path)

def cpu_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

def rng_state(order):
    import torch,numpy as np
    n=np.random.get_state()
    return dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),order=order.get_state(),
        python=random.getstate(),numpy=[n[0],n[1].tolist(),n[2],n[3],n[4]])

def restore_rng(state,order):
    import torch,numpy as np
    torch.set_rng_state(state['cpu']);torch.cuda.set_rng_state_all(state['cuda']);order.set_state(state['order'])
    random.setstate(state['python']);n=state['numpy'];np.random.set_state((n[0],np.asarray(n[1],dtype=np.uint32),*n[2:]))

def setup(seed):
    import torch,numpy as np
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=True)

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
