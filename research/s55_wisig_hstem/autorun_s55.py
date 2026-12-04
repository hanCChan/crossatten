"""Persistent training and sealed evaluation coordinator, with append-only logs."""
from s55_common import *
import subprocess,sys

def run():
    plan=read(PUB/'S55_REGISTRATION.json')
    assert plan['status']=='FROZEN_AUTHORIZED' and len(plan['jobs'])==72
    status=dict(status='STARTING',coordinator_pid=os.getpid(),started_at=now(),
        registration_sha256=digest(PUB/'S55_REGISTRATION.json'),planned_stages=72,
        stdout=str(EXEC/'S55_FORMAL.stdout.log'),stderr=str(EXEC/'S55_FORMAL.stderr.log'))
    for phase,args in (('TRAINING',['train_s55.py','fit']),('EVALUATION',['evaluate_s55.py']),('REPORTING',['report_s55.py'])):
        cmd=[sys.executable,'-u','-X','utf8',str(HERE/args[0]),*args[1:]]
        print(now(),'S55',phase,flush=True)
        child=subprocess.Popen(cmd,cwd=ROOT)
        status.update(status=phase,child_pid=child.pid,phase_started_at=now(),command=cmd)
        write(PUB/'S55_EXECUTION_STATUS.json',status)
        code=child.wait()
        if code:
            status.update(status='FAILED',failed_phase=phase,exit_code=code,updated_at=now())
            write(PUB/'S55_EXECUTION_STATUS.json',status);raise RuntimeError('S55 '+phase+' failed')
    status.update(status='COMPLETE',updated_at=now(),training_stages_completed=72)
    write(PUB/'S55_EXECUTION_STATUS.json',status)

if __name__=='__main__':run()
