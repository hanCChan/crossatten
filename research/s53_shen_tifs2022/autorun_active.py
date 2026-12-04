"""Execute the author-amended 24-stage training matrix and gated evaluation."""
from datetime import datetime,timezone,timedelta
from pathlib import Path
import json,os,subprocess,sys
from dataset import HERE,EXEC,PUB,digest,write_json

ROOT=HERE.parents[1]
STATUS=PUB/"S53_EXECUTION_STATUS.json"


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def run():
    amendment=PUB/"S53_SCOPE_AMENDMENT.json"
    scope=json.loads(amendment.read_text(encoding="utf-8"))
    count=len(scope["retained_job_ids"])
    if count!=24 or scope["status"]!="AUTHOR_AUTHORIZED":
        raise ValueError("Scope amendment incomplete")
    state=dict(status="STARTING",started_at=now(),coordinator_pid=os.getpid(),
        registration_sha256=digest(PUB/"S53_REGISTRATION.json"),scope_amendment_sha256=digest(amendment),
        data_freeze_sha256=digest(PUB/"S53_DATA_FREEZE.json"),planned_training_stages=count,
        excluded_methods=scope["excluded_methods"],
        stdout="D:/crossatten/.execution-s53/S53_ACTIVE.stdout.log",
        stderr="D:/crossatten/.execution-s53/S53_ACTIVE.stderr.log")
    write_json(STATUS,state)
    for phase,script in (("TRAINING","active_protocol.py"),("EVALUATION","evaluate_active.py")):
        command=[sys.executable,"-u","-X","utf8",str(HERE/script)]
        state.update(status=phase,phase_started_at=now(),command=command)
        print(now(),"S53 amended phase",phase,"stages",count,flush=True)
        child=subprocess.Popen(command,cwd=ROOT)
        state["child_pid"]=child.pid
        write_json(STATUS,state)
        code=child.wait()
        if code:
            state.update(status="FAILED",failed_phase=phase,exit_code=code,updated_at=now())
            write_json(STATUS,state)
            raise RuntimeError(f"S53 amended {phase} failed with exit code {code}")
    state.update(status="TRAINED_AND_EVALUATED",training_stages_completed=count,updated_at=now(),
                 evaluation_seal_sha256=digest(HERE/"results/S53_EVALUATION_SEAL.json"))
    write_json(STATUS,state)
    print(now(),"S53 all 24 retained stages sealed and evaluated",flush=True)


if __name__=="__main__":
    run()
