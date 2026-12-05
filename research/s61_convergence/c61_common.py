"""Bookkeeping for the authorized convergence study, isolated from frozen S60."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
from hashlib import file_digest,sha256
import json,csv,os
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
EXEC=Path('D:/crossatten/.execution-s61');PUB=HERE/'evidence';OUT=HERE/'results';RUNS=EXEC/'runs'
REG=PUB/'CONVERGENCE_REGISTRATION_v2.json';FINAL=PUB/'FINAL_MODEL_CONFIG.json'

def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p):
    with Path(p).open('rb') as f:return file_digest(f,'sha256').hexdigest()
def semantic(v):return sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8',newline='\n');tmp.replace(p)
def write_csv(p,rows):
    if not rows:raise ValueError('Do not emit a misleading empty result table')
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def event(**v):
    EXEC.mkdir(parents=True,exist_ok=True)
    with (EXEC/'ACCESS.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(time=now(),**v))+'\n')
def immutable(p,v):
    if Path(p).exists():
        previous=read(p)
        if previous!=v:raise ValueError('Keep the existing freeze: '+str(p))
    else:write(p,v)
def status(phase,**v):
    write(EXEC/'STATUS.json',dict(phase=phase,time=now(),**v));write(HERE/'STATUS.json',read(EXEC/'STATUS.json'))
def atomic_torch(p,v):
    import torch
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');torch.save(v,tmp);tmp.replace(p)
