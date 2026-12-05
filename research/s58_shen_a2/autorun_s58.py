"""Persistent source training, sealed Dev evaluation and report coordinator."""
from s58 import *

def main():
    plan=verified_plan()
    if (OUT/'S58_EVALUATION_SEAL.json').exists():raise FileExistsError('Completed Dev evaluation is immutable; use existing outputs')
    state=dict(status='STARTING',started_at=now(),coordinator_pid=old.os.getpid(),new_fits=6,
        registration_sha256=digest(REG),stdout=str(EXEC/'S58_FORMAL.stdout.log'),stderr=str(EXEC/'S58_FORMAL.stderr.log'))
    for phase,args in (('TRAINING',['s58.py','fit']),('EVALUATION',['results_s58.py','evaluate']),('REPORTING',['results_s58.py','report'])):
        command=[sys.executable,'-u','-X','utf8',str(HERE/args[0]),*args[1:]]
        print(now(),'S58',phase,flush=True);child=subprocess.Popen(command,cwd=ROOT)
        state.update(status=phase,child_pid=child.pid,phase_started_at=now(),command=command);write(PUB/'S58_EXECUTION_STATUS.json',state)
        code=child.wait()
        if code:
            state.update(status='FAILED',failed_phase=phase,exit_code=code,updated_at=now())
            write(PUB/'S58_EXECUTION_STATUS.json',state);raise RuntimeError('S58 '+phase+' failed')
    state.update(status='COMPLETE',updated_at=now(),completed_fits=6);write(PUB/'S58_EXECUTION_STATUS.json',state)

if __name__=='__main__':main()
