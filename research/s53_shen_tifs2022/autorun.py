"""Run the authorized training matrix and evaluate only after complete sealing."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import os
import subprocess
import sys
import traceback
from dataset import HERE,EXEC,PUB,digest,write_json

ROOT=HERE.parents[1]
STATUS=PUB/"S53_EXECUTION_STATUS.json"


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def run():
    registration=PUB/"S53_REGISTRATION.json"
    data=PUB/"S53_DATA_FREEZE.json"
    if not registration.exists() or not data.exists():
        raise FileNotFoundError("Actual frozen data and formal registration are required")
    binding=dict(registration_sha256=digest(registration),data_freeze_sha256=digest(data))
    state=dict(status="STARTING",started_at=now(),coordinator_pid=os.getpid(),**binding)
    write_json(STATUS,state)
    for phase,args in (("TRAINING",["execution.py","fit"]),("EVALUATION",["evaluate.py"])):
        command=[sys.executable,"-u","-X","utf8",str(HERE/args[0]),*args[1:]]
        state.update(status=phase,phase_started_at=now(),command=command)
        print(now(),"S53 phase",phase,flush=True)
        child=subprocess.Popen(command,cwd=ROOT)
        state["child_pid"]=child.pid
        write_json(STATUS,state)
        code=child.wait()
        if code:
            state.update(status="FAILED",failed_phase=phase,exit_code=code,updated_at=now())
            write_json(STATUS,state)
            raise RuntimeError(f"S53 {phase} failed with exit code {code}; later phases were not started")
    state.update(status="TRAINED_AND_EVALUATED",training_stages_completed=27,
                 updated_at=now(),evaluation_seal_sha256=digest(HERE/"results/S53_EVALUATION_SEAL.json"))
    write_json(STATUS,state)
    print(now(),"S53 all 27 stages sealed and ten-scene evaluation complete",flush=True)


if __name__=="__main__":
    run()
