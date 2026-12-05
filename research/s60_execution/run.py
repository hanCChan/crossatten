"""Single-GPU durable S60 queue: train, seal, evaluate, archive and publish each study."""
from pathlib import Path
import sys,subprocess,json,hashlib,traceback,zipfile,os
from datetime import datetime,timezone,timedelta
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
EXEC=Path('D:/crossatten/.execution-s60');OUTPUT=Path('D:/crossatten/outputs')
SCOPES=['research/s60_execution','research/s60_depth','research/s60_external']


def now():return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8');tmp.replace(path)
    if path.name=='STATUS.json':
        public=HERE/'S60_STATUS.json';public.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


def command(args):
    print(now(),'RUN',args,flush=True);subprocess.run(args,cwd=ROOT,check=True)


def python(path,*args):command([sys.executable,'-u',str(ROOT/path),*args])


def publish(label):
    command(['git','add','--',*SCOPES])
    diff=subprocess.run(['git','diff','--cached','--quiet','--',*SCOPES],cwd=ROOT)
    if diff.returncode==1:
        command(['git','commit','-m',label,'--',*SCOPES])
    elif diff.returncode!=0:raise RuntimeError('git diff failed')
    command(['git','push','origin','HEAD:writing/tifs-hstem-submission'])


def archive(label,execution,code_directory):
    OUTPUT.mkdir(parents=True,exist_ok=True);path=OUTPUT/(label+'.zip');temporary=path.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for root in [ROOT/code_directory,execution/'runs']:
            for p in sorted(root.rglob('*')):
                if not p.is_file() or '__pycache__' in p.parts or p.suffix=='.pyc' or p.name=='resume.pt':continue
                prefix='research' if root==ROOT/code_directory else 'runs'
                z.write(p,prefix+'/'+p.relative_to(root).as_posix())
    temporary.replace(path)
    with path.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    path.with_suffix('.zip.sha256').write_text(h+'  '+path.name+'\n',encoding='ascii')
    write(EXEC/(label+'_DELIVERY.json'),dict(time=now(),path=str(path),sha256=h,bytes=path.stat().st_size))


def main():
    EXEC.mkdir(parents=True,exist_ok=True);errors=[]
    # One queue owns the GPU and publication; OS lock survives a stale lock file.
    with (EXEC/'queue.lock').open('a+b') as lock:
        if lock.seek(0,2)==0:lock.write(b'0');lock.flush()
        lock.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if '--wait-source-pid' in sys.argv:
            pid=int(sys.argv[sys.argv.index('--wait-source-pid')+1])
            write(EXEC/'STATUS.json',dict(status='WAITING_FOR_ACTIVE_SOURCE_GRID',pid=pid,time=now()))
            subprocess.run(['powershell','-NoProfile','-Command',f'Wait-Process -Id {pid} -ErrorAction SilentlyContinue'],
                creationflags=subprocess.CREATE_NO_WINDOW,check=False)
        # Continue B/C even if a baseline's source-readiness check fails.
        for stage in ('A','B','C'):
            try:
                write(EXEC/'STATUS.json',dict(status='RUNNING',stage=stage,time=now(),errors=errors))
                if stage=='A':
                    decision=ROOT/'research/s60_external/evidence/S60A_SOURCE_DECISION.json'
                    if not decision.exists():python(Path('research/s60_external/source_tune.py'))
                    if json.loads(decision.read_text(encoding='utf-8'))['status']!='PASS':
                        errors.append(dict(stage='A',status='SOURCE_REVIEW_REQUIRED',details='Source-only grid did not pass for all directions; no target evaluation.'))
                        continue
                    if not (ROOT/'research/s60_external/evidence/S60A_REGISTRATION.json').exists() and not (ROOT/'research/s60_external/evidence/S60A_ADDITIONAL_RECOVERY.json').exists():
                        python(Path('research/s60_external/recovery_check.py'))
                    python(Path('research/s60_external/external.py'),'register')
                    python(Path('research/s60_external/external.py'),'fit')
                    python(Path('research/s60_external/finish.py'))
                    archive('S60_A_RESULTS',Path('D:/crossatten/.execution-s60a'),Path('research/s60_external'))
                else:
                    python(Path('research/s60_depth/study.py'),'register')
                    python(Path('research/s60_depth/study.py'),'fit'+stage)
                    python(Path('research/s60_depth/finish.py'),stage)
                    archive('S60_'+stage+'_RESULTS',Path('D:/crossatten/.execution-s60bc'),Path('research/s60_depth'))
                python(Path('research/s60_execution/coverage.py'))
                publish('Report all sealed S60-'+stage+' results including unsuccessful fits')
            except Exception as exc:
                item=dict(stage=stage,status='ERROR_RESUMABLE',time=now(),error=type(exc).__name__,traceback=traceback.format_exc())
                errors.append(item);write(EXEC/('ERROR_'+stage+'.json'),item)
                print(item['traceback'],flush=True)
        status='COMPLETE' if not errors else 'PARTIAL_REQUIRES_REVIEW'
        write(EXEC/'STATUS.json',dict(status=status,time=now(),errors=errors))
        try:publish('Record S60 completion status and source-only diagnostic evidence')
        except Exception:write(EXEC/'PUBLISH_ERROR.json',dict(time=now(),traceback=traceback.format_exc()))


if __name__=='__main__':main()
