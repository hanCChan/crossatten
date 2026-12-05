"""Durable continuation; leave the existing54-stage queue untouched and wait for its lock."""
from c61_common import *
import subprocess,sys,traceback,zipfile,time


def command(script,*args):
    print(now(),'RUN',script,*args,flush=True)
    subprocess.run([sys.executable,'-u',str(HERE/script),*args],cwd=ROOT,check=True)


def publish(message):
    scope='research/s61_convergence'
    subprocess.run(['git','add','--',scope],cwd=ROOT,check=True)
    different=subprocess.run(['git','diff','--cached','--quiet','--',scope],cwd=ROOT).returncode
    if different==1:subprocess.run(['git','commit','-m',message,'--',scope],cwd=ROOT,check=True)
    elif different:raise RuntimeError('git diff failed')
    last=None
    for _ in range(3):
        last=subprocess.run(['git','-c','http.version=HTTP/1.1','-c','http.lowSpeedTime=30','-c','http.lowSpeedLimit=1024','push','origin','HEAD:writing/tifs-hstem-submission'],cwd=ROOT)
        if last.returncode==0:return
        time.sleep(3)
    raise RuntimeError('Results committed locally; GitHub push failed3attempts')


def archive():
    path=Path('D:/crossatten/outputs/S61_CONVERGENCE_RESULTS.zip');tmp=path.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for base,prefix in [(HERE,'research'),(RUNS,'runs')]:
            for p in base.rglob('*'):
                if p.is_file() and '__pycache__' not in p.parts and p.name!='resume.pt':z.write(p,prefix+'/'+p.relative_to(base).as_posix())
    tmp.replace(path);path.with_suffix('.zip.sha256').write_text(digest(path)+'  '+path.name+'\n',encoding='ascii')
    write(PUB/'DELIVERY.json',dict(path=str(path),sha256=digest(path),bytes=path.stat().st_size))


def main():
    EXEC.mkdir(parents=True,exist_ok=True)
    try:
        with (EXEC/'runner.lock').open('a+b') as lock:
            import msvcrt
            if lock.seek(0,2)==0:lock.write(b'0');lock.flush()
            lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            if '--wait-pid' in sys.argv:
                pid=int(sys.argv[sys.argv.index('--wait-pid')+1]);status('WAITING_FOR_UNMODIFIED_S60',pid=pid)
                subprocess.run(['powershell','-NoProfile','-Command',f'Wait-Process -Id {pid} -ErrorAction SilentlyContinue'],creationflags=subprocess.CREATE_NO_WINDOW)
            # Retain the GPU queue lock until the continuation ends.
            with Path('D:/crossatten/.execution-s60/queue.lock').open('r+b') as oldlock:
                oldlock.seek(0);msvcrt.locking(oldlock.fileno(),msvcrt.LK_NBLCK,1)
                command(Path('converge.py'),'register')
                status('MAIN_DATASET_ABLATIONS');command(Path('converge.py'),'ablations');publish('Report all finite main-data convergence ablations')
                status('SOURCE_ONLY_WAVEFORM_RECIPE');command(Path('converge.py'),'waveform');publish('Freeze one final hierarchy and source-only waveform rules')
                status('SOURCE_ONLY_BASELINE_REPAIR');command(Path('external_baselines.py'));publish('Retain successful native baselines and report complete repaired cohorts')
                status('FIVE_ENTRY_FINAL_CORE');command(Path('converge.py'),'final')
                status('FINAL_TABLES_AND_EFFICIENCY');command(Path('export.py'));publish('Report frozen five-entry core and complete baseline qualification')
                if read(OUT/'COMPLETION_CHECK.json')['status']!='COMPLETE_TABLES':
                    status('INCOMPLETE_BASELINE_QUALIFICATION',counts=read(OUT/'COMPLETION_CHECK.json')['applicable_source_qualified_external_methods']);archive();publish('Record remaining baseline qualification gaps');return
                status('POST_FREEZE_PROTECTED_CONFIRMATION');command(Path('confirm.py'))
                archive();status('COMPLETE_WITH_FROZEN_PROTECTED_CONFIRMATION');publish('Archive final model, all outcomes and once-only protected confirmation')
    except BaseException as exc:
        write(HERE/'ERROR.json',dict(time=now(),type=type(exc).__name__,traceback=traceback.format_exc()))
        status('STOPPED_ERROR_RESUMABLE',error=type(exc).__name__)
        try:publish('Record convergence continuation error without changing frozen experiments')
        except Exception:pass
        raise


if __name__=='__main__':main()
