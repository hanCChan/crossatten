"""Apply the author's scoped removal of ASKNet without changing retained fits."""
from execution import *
import numpy as np

AMENDMENT=PUB/"S53_SCOPE_AMENDMENT.json"
ACTIVE_SEAL=PUB/"S53_ACTIVE_CHECKPOINT_SEAL.json"


def active_plan():
    base=verified_plan()
    amendment=json.loads(AMENDMENT.read_text(encoding="utf-8"))
    if (amendment["status"]!="AUTHOR_AUTHORIZED" or amendment["parent_registration_sha256"]!=digest(REG)
            or amendment["excluded_methods"]!=["ASKNet-LoRa"]):
        raise ValueError("Scope amendment does not match the frozen parent protocol")
    for name,expected in amendment["active_code_sha256"].items():
        if digest(HERE/name)!=expected:
            raise ValueError("Scope execution code changed: "+name)
    retained=[j for j in base["jobs"] if j["arm"] not in amendment["excluded_methods"]]
    if [j["id"] for j in retained]!=amendment["retained_job_ids"] or len(retained)!=24:
        raise ValueError("Retained job matrix differs from author scope")
    if sha256(json.dumps(retained,sort_keys=True,separators=(",",":")).encode()).hexdigest()!=amendment["retained_jobs_sha256"]:
        raise ValueError("A retained job configuration changed")
    if sum(j["update_limit"] for j in retained)!=294540:
        raise ValueError("Amended update budget differs")
    methods=list(dict.fromkeys(j["arm"] for j in retained))
    if len(methods)!=8 or any([j["seed"] for j in retained if j["arm"]==m]!=[5101,5102,5103] for m in methods):
        raise ValueError("Retained method/seed coverage differs")
    return dict(base,jobs=retained,active_methods=methods,maximum_training_stages=24,
                maximum_optimizer_updates=294540,scope_amendment_sha256=digest(AMENDMENT))


def active_provenance():
    return dict(registration_sha256=digest(REG),scope_amendment_sha256=digest(AMENDMENT))


def active_seal():
    plan=active_plan()
    if not ACTIVE_SEAL.exists():
        raise PermissionError("Target prediction is locked until all 24 retained stages are sealed")
    base_binding=dict(registration_sha256=digest(REG))
    fits=[verify_fit(RUNS/j["id"],j,base_binding) for j in plan["jobs"]]
    seal=json.loads(ACTIVE_SEAL.read_text(encoding="utf-8"))
    if seal!={"provenance":active_provenance(),"fits":fits}:
        raise ValueError("Amended checkpoint seal differs")
    return plan


def target_arrays(roles):
    active_seal()
    freeze=json.loads((PUB/"S53_DATA_FREEZE.json").read_text(encoding="utf-8"))
    result={}
    allowed={s["id"] for s in SCENARIOS}
    for role in roles:
        if role not in allowed:
            raise PermissionError("Unregistered target scene")
        item=freeze["arrays"][role]
        path=Path(item["path"])
        if digest(path)!=item["sha256"] or digest(PUB/item["ledger"])!=item["ledger_sha256"]:
            raise ValueError("Frozen target cache or ledger changed")
        with np.load(path,allow_pickle=False) as f:
            x,y=f["x"],f["y"]
        if x.shape!=(2000,2,8192) or y.shape!=(2000,):
            raise ValueError("Malformed registered target cache")
        result[role]=(torch.from_numpy(x).cuda(),torch.from_numpy(y).cuda())
    return result


def run():
    plan=active_plan()
    # Existing configurations and epoch resumes retain their exact parent binding.
    # The active seal additionally binds the explicit author scope amendment.
    base_binding=dict(registration_sha256=digest(REG))
    with exclusive(RUNS):
        source=arrays(("train","validation"))
        for job in plan["jobs"]:
            print("S53 active job",job["id"],"reuse" if (RUNS/job["id"]/"result.json").exists() else "fit/resume",flush=True)
            fit(job,source,base_binding)
        fits=[verify_fit(RUNS/j["id"],j,base_binding) for j in plan["jobs"]]
        write_json(ACTIVE_SEAL,dict(provenance=active_provenance(),fits=fits))
        print("S53 all 24 retained stages sealed; ASKNet excluded by author",flush=True)


if __name__=="__main__":
    run()
