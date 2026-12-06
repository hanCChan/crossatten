"""After S60, profile source-only and stop at the requested review gate."""
from qreview_common import *
import sys,subprocess,traceback


def state(phase,**kw):
    value=dict(time=now(),phase=phase,**kw);write(EXEC/'STATUS.json',value);write(HERE/'STATUS.json',value)


def run_command(script):
    print(now(),'RUN',script,flush=True);subprocess.run([sys.executable,'-u',str(HERE/script)],cwd=ROOT,check=True)


def main(pid):
    EXEC.mkdir(parents=True,exist_ok=True)
    try:
        with (EXEC/'review.lock').open('a+b') as f:
            import msvcrt
            if f.seek(0,2)==0:f.write(b'0');f.flush()
            f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            state('WAITING_FOR_S60_REVIEW_BOUNDARY',pid=pid,S61_formal_training_allowed=False)
            subprocess.run(['powershell','-NoProfile','-Command',f'Wait-Process -Id {int(pid)} -ErrorAction SilentlyContinue'],creationflags=subprocess.CREATE_NO_WINDOW)
            with Path('D:/crossatten/.execution-s60/queue.lock').open('r+b') as old:
                old.seek(0);msvcrt.locking(old.fileno(),msvcrt.LK_NBLCK,1)
                state('ISOLATED_SOURCE_PROFILING',S61_formal_training_allowed=False)
                run_command('profile_after_s60.py');run_command('analyze_logs.py');run_command('collect_budget.py');run_command('prepare_review.py')
            state('QUEUE_REVIEW_REQUIRED',plan_sha256=digest(PLAN),S61_formal_training_allowed=False,
                next_action='Review the concrete updated timing/reuse matrix. No S61 fit is started by this process.')
            write(OLD/'STATUS.json',dict(phase='QUEUE_REVIEW_HOLD',time=now(),scope_amendment=str(PLAN),formal_training_started=False))
            write(Path('D:/crossatten/.execution-s61/STATUS.json'),read(OLD/'STATUS.json'))
            try:
                from slim_runner import publish
                publish('Report measured reduced queue budget; retain pre-S61 review hold')
            except Exception as exc:
                write(HERE/'PUBLICATION_ERROR.json',dict(time=now(),exception=type(exc).__name__,
                    local_review_material_complete=True,S61_formal_training_allowed=False,traceback=traceback.format_exc()))
                print('Review material is ready locally; publication failed:',type(exc).__name__,flush=True)
    except Exception as exc:
        write(HERE/'REVIEW_ERROR.json',dict(time=now(),exception=type(exc).__name__,traceback=traceback.format_exc()))
        state('REVIEW_DIAGNOSTIC_FAILED_NO_S61_FITS',S61_formal_training_allowed=False,exception=type(exc).__name__);raise


if __name__=='__main__':main(int(sys.argv[1]))
