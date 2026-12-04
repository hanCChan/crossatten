"""Persistent six-fit training, seal, A/B evaluation and report coordinator."""
from s56_common import *
import subprocess

def main():
    plan=read(PUB/'S56_REGISTRATION.json');assert plan['status']=='FROZEN_AUTHORIZED' and len(plan['jobs'])==6
    state=dict(status='STARTING',coordinator_pid=os.getpid(),started_at=now(),new_fits=6,registration_sha256=digest(PUB/'S56_REGISTRATION.json'))
    if (OUT/'S56_EVALUATION_SEAL.json').exists():raise FileExistsError('Completed evaluation is immutable; use existing reports')
    for phase,args in (('TRAINING',['train_s56.py','fit']),('EVALUATION',['evaluate_s56.py']),('REPORTING',['report_s56.py'])):
        command=[sys.executable,'-u','-X','utf8',str(HERE/args[0]),*args[1:]]
        print(now(),'S56',phase,flush=True);child=subprocess.Popen(command,cwd=ROOT)
        state.update(status=phase,child_pid=child.pid,phase_started_at=now(),command=command)
        write(PUB/'S56_EXECUTION_STATUS.json',state)
        code=child.wait()
        if code:
            state.update(status='FAILED',failed_phase=phase,exit_code=code,updated_at=now())
            write(PUB/'S56_EXECUTION_STATUS.json',state);raise RuntimeError('S56 '+phase+' failed')
    state.update(status='COMPLETE',updated_at=now(),new_fits_completed=6);write(PUB/'S56_EXECUTION_STATUS.json',state)

if __name__=='__main__':main()
