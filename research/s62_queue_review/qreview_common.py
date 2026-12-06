"""Independent review artifacts; never edit frozen S60/S61 registrations."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
from hashlib import file_digest,sha256
import json,csv
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
EXEC=Path('D:/crossatten/.execution-s62');PUB=HERE/'evidence'
OLD=ROOT/'research/s61_convergence';PLAN=PUB/'SLIM_EXECUTION_PLAN.json';DECISION=PUB/'QUEUE_REVIEW_DECISION.json'

def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p):
    with Path(p).open('rb') as f:return file_digest(f,'sha256').hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8',newline='\n');tmp.replace(p)
def write_csv(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def require_review():
    if not DECISION.exists():raise PermissionError('S61 review gate: no decision exists')
    d=read(DECISION)
    if d.get('status')!='APPROVED' or d.get('approved_plan_sha256')!=digest(PLAN) or not d.get('user_authority'):
        raise PermissionError('S61 review gate: concrete current plan has not been approved')
    return d
