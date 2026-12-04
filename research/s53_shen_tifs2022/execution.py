"""S53 guarded, resumable training for frozen data and registered baseline recipes."""
from pathlib import Path
from hashlib import sha256
import argparse
import math
import json

from baseline_models import *
from dataset import EXEC,PUB,FILES,SCENARIOS,digest,write_json,write_csv
from run_experiment import atomic_torch,cpu_model,exclusive,rng_state,restore_rng,setup,learning_rate,shared_hash
from train_final import train_epoch as frozen_a2_epoch
from train_22tx import project_dependencies

REG=PUB/"S53_REGISTRATION.json"
RUNS=EXEC/"runs"
TOKENIZERS=CORE[:3]


def arrays(roles):
    roles=tuple(roles)
    if any(role not in ("train","validation") for role in roles):
        verified_seal()
    freeze=json.loads((PUB/"S53_DATA_FREEZE.json").read_text(encoding="utf-8"))
    if freeze["status"]!="DATA_VERIFIED":
        raise ValueError("Data audit incomplete")
    result={}
    import numpy as np
    for role in roles:
        item=freeze["arrays"][role]
        path=Path(item["path"])
        if digest(path)!=item["sha256"] or digest(PUB/item["ledger"])!=item["ledger_sha256"]:
            raise ValueError("Packet cache or ledger changed")
        with np.load(path,allow_pickle=False) as f:
            x,y=f["x"],f["y"]
        if x.shape!=(item["packets"],2,8192) or y.shape!=(item["packets"],):
            raise ValueError("Malformed IQ cache")
        result[role]=(torch.from_numpy(x).cuda(),torch.from_numpy(y).cuda())
    return result


def source_bindings():
    paths=set(project_dependencies())
    paths.update(HERE.glob("*.py"))
    paths.add(ROOT/"24-lora-external-audit/UPSTREAM.json")
    manifest=json.loads((ROOT/"24-lora-external-audit/UPSTREAM.json").read_text(encoding="utf-8"))
    for repo in manifest["repos"]:
        for item in repo["files"]:
            path=ROOT/"24-lora-external-audit/_upstream"/repo["repo"]/item["path"]
            if digest(path)!=item["sha256"]:
                raise ValueError("Pinned external source changed")
            paths.add(path)
    wave=ROOT/"external/WaveMLP-RFF"
    import subprocess
    revision=subprocess.check_output(["git","-C",str(wave),"rev-parse","HEAD"],text=True).strip()
    dirty=subprocess.check_output(["git","-C",str(wave),"status","--porcelain","--untracked-files=no"],text=True)
    if revision!="1ade72d0082428db2087633a44ae533f1022ca22" or dirty.strip():
        raise ValueError("WaveMLP source changed")
    paths.update((wave/"backbones").rglob("*.py"))
    return {str(p.resolve()):digest(p) for p in sorted(paths)}


def jobs():
    result=[]
    for method in METHODS:
        rule=recipe(method)
        for seed in (5101,5102,5103):
            model=build(method,seed)
            result.append(dict(id=f"{method}__{seed}",arm=method,seed=seed,seed_label=seed,
                parameters=sum(p.numel() for p in model.parameters()),
                real_degrees_of_freedom=sum(p.numel()*(2 if p.is_complex() else 1) for p in model.parameters()),
                train_packets=3600,validation_packets=400,batch_unique_packets=rule["batch"],
                epoch_limit=rule["epochs"],updates_per_epoch=math.ceil(3600/rule["batch"]),
                update_limit=rule["epochs"]*math.ceil(3600/rule["batch"]),recipe=rule,
                shared_initial_sha256=shared_hash(model) if method in TOKENIZERS else None))
            del model
    for seed in (5101,5102,5103):
        controls=[j for j in result if j["seed"]==seed and j["arm"] in TOKENIZERS]
        if len({j["shared_initial_sha256"] for j in controls})!=1:
            raise ValueError("Shared tokenizer initialization mismatch")
    if [next(j["parameters"] for j in result if j["arm"]==a) for a in TOKENIZERS] != [133690,134190,138346]:
        raise ValueError("Tokenizer architecture changed")
    return result


def register():
    data=PUB/"S53_DATA_FREEZE.json"
    if not data.exists():
        raise FileNotFoundError("S53 verified data freeze required before scientific registration")
    engineering=PUB/"S53_ENGINEERING.json"
    if not engineering.exists():
        raise FileNotFoundError("Engineering entry checks required")
    check=json.loads(engineering.read_text(encoding="utf-8"))
    if check["status"]!="PASS_SYNTHETIC" or check["source_code_sha256"]!=digest(HERE/"engineering.py"):
        raise ValueError("Engineering check incomplete or stale")
    if any(digest(path)!=d for path,d in check["dependency_sha256"].items()):
        raise ValueError("Engineering-tested code changed")
    freeze=json.loads(data.read_text(encoding="utf-8"))
    if freeze["status"]!="DATA_VERIFIED" or digest(PUB/"S53_FILES.json")!=freeze["files_sha256"]:
        raise ValueError("Data audit incomplete or changed")
    matrix=jobs()
    plan=dict(status="FROZEN_AUTHORIZED",authority="User S53 end-to-end instruction and expanded baseline reply",
         base_commit="e03062204cc46ec0c5ef84415c19b2b9d4029fd7",data_freeze_sha256=digest(data),
         code_sha256={p.name:digest(p) for p in (Path(__file__),HERE/"baseline_models.py",HERE/"dataset.py")},
         physics_sha256=digest(ROOT/"research/s51_physics/physical.py"),
         source_packet_split="360/40 by source per-TX row order; no target validation",
         dependency_sha256=source_bindings(),engineering_sha256=digest(engineering),
         jobs=matrix,scenarios=SCENARIOS,
         maximum_training_stages=len(matrix),maximum_optimizer_updates=sum(j["update_limit"] for j in matrix),
         metric_groups=dict(all=[s["id"] for s in SCENARIOS],static=[s["id"] for s in SCENARIOS if s["channel"]=="static"],
                            dynamic=[s["id"] for s in SCENARIOS if s["channel"]!="static"],
                            los=[s["id"] for s in SCENARIOS if s["los"]],nlos=[s["id"] for s in SCENARIOS if not s["los"]]),
         metrics=["TX-equal accuracy","Macro-F1","per-TX recall","confusion matrix","seed SD","paired mean gain"],
         diagnostics=dict(scenarios=["D1","D4","D9","D10"],packets_per_tx_per_scene=10,
            selection="first ten frozen rows per TX in each diagnostic scene",
            cfo_hz=[-200,-100,-50,-25,0,25,50,100,200],
            outcomes=["all-packet decision flip","clean-correct error flip","accuracy"],
            estimation="1024-sample repeated-chirp correlation; principal CFO modulo 976.5625 Hz, not absolute CFO"),
         selection="minimum source-validation CE, earliest exact tie",
         exposure="official source/data audit; do not assume shared TX identities with TMC2024",
         evaluation_gate="all registered training stages complete and weight seals verified")
    if REG.exists() and json.loads(REG.read_text(encoding="utf-8"))!=plan:
        raise ValueError("Existing scientific registration differs")
    write_json(REG,plan)
    return plan


def verified_plan():
    plan=json.loads(REG.read_text(encoding="utf-8"))
    if plan["status"]!="FROZEN_AUTHORIZED" or digest(PUB/"S53_DATA_FREEZE.json")!=plan["data_freeze_sha256"]:
        raise ValueError("Unfrozen data or protocol")
    if any(digest(HERE/name)!=d for name,d in plan["code_sha256"].items()):
        raise ValueError("Frozen execution code changed")
    if digest(ROOT/"research/s51_physics/physical.py")!=plan["physics_sha256"]:
        raise ValueError("Frozen A2 augmentation changed")
    if any(digest(path)!=d for path,d in plan["dependency_sha256"].items()):
        raise ValueError("Frozen imported source or upstream snapshot changed")
    if digest(PUB/"S53_ENGINEERING.json")!=plan["engineering_sha256"]:
        raise ValueError("Engineering evidence changed")
    return plan


def initialized(job):
    setup(job["seed"])
    torch.backends.cudnn.allow_tf32=False
    model=build(job["arm"],job["seed"]).cuda()
    if sum(p.numel() for p in model.parameters())!=job["parameters"]:
        raise ValueError("Registered parameter count differs")
    if job["arm"] in TOKENIZERS and shared_hash(model)!=job["shared_initial_sha256"]:
        raise ValueError("Shared initialization differs")
    r=job["recipe"]
    if r["optimizer"]=="AdamW":
        opt=torch.optim.AdamW(model.parameters(),lr=r["lr"],weight_decay=r["weight_decay"])
    elif r["optimizer"]=="SGD":
        opt=torch.optim.SGD(model.parameters(),lr=r["lr"],momentum=r["momentum"])
    else:
        opt=torch.optim.Adam(model.parameters(),lr=r["lr"],weight_decay=r["weight_decay"])
    return model,opt,generator(job["seed"]),generator(job["seed"]+1)


def loss_for(model,method,x,y,noise,channel,epoch):
    if method==MA:
        values=spectrum(pair_views(channel,x,noise))
        logits,z=model(values)
        return pair_loss(logits,z,y.repeat(2))
    if method=="Shen-CIS-CE":
        from xa.frontends import awgn
        x=awgn(x,0,49,noise)
    logits,z=forward(model,method,x,epoch)
    loss=F.cross_entropy(logits,y)
    if method=="IB-RFF-stage2":
        loss=loss+.004*s24.hsic(z,normalize(x)).cuda()
    return loss


def step_epoch(model,opt,order,noise,channel,job,epoch,x,y):
    if job["arm"] in TOKENIZERS:
        return frozen_a2_epoch(model,opt,order,channel,job,epoch,x,y)
    model.train()
    total=torch.zeros((),device="cuda")
    for ids in torch.randperm(len(y),generator=order,device="cuda").split(job["batch_unique_packets"]):
        loss=loss_for(model,job["arm"],x[ids],y[ids],noise,channel,epoch)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training objective")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        total+=loss.detach()*len(ids)
    return float(total/len(y))


@torch.inference_mode()
def predict(model,method,x):
    model.eval()
    return torch.cat([forward(model,method,b)[0] for b in x.split(128)])


def verify_fit(folder,job,provenance):
    result=json.loads((folder/"result.json").read_text(encoding="utf-8"))
    if result["job"]!=job or result["provenance"]!=provenance or result["status"]!="COMPLETE":
        raise ValueError("Fit registration mismatch")
    if any(digest(folder/name)!=d for name,d in result["sealed_sha256"].items()):
        raise ValueError("Sealed fit bytes changed")
    if not 0<result["selected_epoch"]<=result["epochs_completed"]<=job["epoch_limit"]:
        raise ValueError("Invalid selected epoch")
    if result["updates"]!=result["epochs_completed"]*job["updates_per_epoch"]:
        raise ValueError("Optimizer update count differs")
    if job["arm"] in TOKENIZERS and result["updates"]!=job["update_limit"]:
        raise ValueError("Tokenizer training budget incomplete")
    return result


def verified_seal():
    plan=verified_plan()
    provenance=dict(registration_sha256=digest(REG))
    path=PUB/"S53_CHECKPOINT_SEAL.json"
    if not path.is_file():
        raise PermissionError("Target prediction is locked until all 27 registered stages are sealed")
    seal=json.loads(path.read_text(encoding="utf-8"))
    results=[verify_fit(RUNS/j["id"],j,provenance) for j in plan["jobs"]]
    if seal!={"provenance":provenance,"fits":results}:
        raise ValueError("Incomplete or changed checkpoint seal")
    return plan


def fit(job,source,provenance):
    folder=RUNS/job["id"]
    if (folder/"result.json").exists():
        return verify_fit(folder,job,provenance)
    folder.mkdir(parents=True,exist_ok=True)
    model,opt,order,noise=initialized(job)
    dependency=None
    if job["arm"]=="IB-RFF-stage2":
        fan=RUNS/f"FAN-stage1__{job['seed_label']}"
        previous=json.loads((fan/"result.json").read_text(encoding="utf-8"))
        verify_fit(fan,previous["job"],provenance)
        dependency=digest(fan/"model.pt")
        model.load_state_dict(torch.load(fan/"model.pt",weights_only=True,map_location="cpu"))
    config=dict(job=job,provenance=provenance,initial_checkpoint_sha256=dependency,
                torch=str(torch.__version__),gpu=torch.cuda.get_device_name())
    (x,y),(vx,vy)=[source[r] for r in ("train","validation")]
    if job["arm"]=="Shen-CIS-CE":
        from xa.frontends import awgn
        vx=awgn(vx,0,49,generator(530000+job["seed"]))
    channel=Channel("cuda")
    rule=job["recipe"]
    scheduler=None
    if job["arm"] not in TOKENIZERS and job["arm"]!=MA:
        factor=.2 if job["arm"]=="Shen-CIS-CE" else .1
        patience=10 if job["arm"] in ("Shen-CIS-CE","ASKNet-LoRa") else 5
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=factor,patience=patience-1,threshold=0.,min_lr=1e-6)
    history,best,best_epoch,best_ce=[],None,0,float("inf")
    resume=folder/"resume.pt"
    if resume.exists():
        saved=torch.load(resume,weights_only=True,map_location="cpu")
        if saved["config"]!=config:
            raise ValueError("Resume configuration differs")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        restore_rng(saved["rng"],order,noise)
        if scheduler:
            scheduler.load_state_dict(saved["scheduler"])
        history,best,best_epoch,best_ce=[saved[k] for k in ("history","best","best_epoch","best_ce")]
        del saved
    else:
        write_json(folder/"config.json",config)
    for epoch in range(len(history)+1,job["epoch_limit"]+1):
        if rule["patience"] and epoch-1-best_epoch>=rule["patience"]:
            break
        loss=step_epoch(model,opt,order,noise,channel,job,epoch,x,y)
        logits=predict(model,job["arm"],vx)
        ce=float(F.cross_entropy(logits,vy))
        if not math.isfinite(ce):
            raise ValueError("Nonfinite validation")
        if ce<best_ce:
            best,best_epoch,best_ce=cpu_model(model),epoch,ce
        history.append(dict(epoch=epoch,training_loss=loss,source_validation_ce=ce,
                            source_validation_accuracy=float((logits.argmax(1)==vy).float().mean()),
                            learning_rate=opt.param_groups[0]["lr"]))
        if scheduler:
            scheduler.step(ce)
        if job["arm"]==MA and epoch>best_epoch and (epoch-best_epoch)%10==0:
            opt.param_groups[0]["lr"]*=.5
        atomic_torch(resume,dict(config=config,model=cpu_model(model),optimizer=opt.state_dict(),
                     scheduler=scheduler.state_dict() if scheduler else None,rng=rng_state(order,noise),
                     history=history,best=best,best_epoch=best_epoch,best_ce=best_ce))
        if epoch==1 or epoch%10==0:
            print(job["id"],epoch,ce,"best",best_epoch,flush=True)
    atomic_torch(folder/"model.pt",best)
    write_csv(folder/"history.csv",history)
    result=dict(status="COMPLETE",job=job,provenance=provenance,selected_epoch=best_epoch,
        validation_ce=best_ce,epochs_completed=len(history),updates=len(history)*job["updates_per_epoch"],
        sealed_sha256={name:digest(folder/name) for name in ("model.pt","history.csv","config.json")})
    write_json(folder/"result.json",result)
    return verify_fit(folder,job,provenance)


def run():
    plan=verified_plan()
    provenance=dict(registration_sha256=digest(REG))
    with exclusive(RUNS):
        source=arrays(("train","validation"))
        for job in plan["jobs"]:
            fit(job,source,provenance)
        results=[verify_fit(RUNS/j["id"],j,provenance) for j in plan["jobs"]]
        write_json(PUB/"S53_CHECKPOINT_SEAL.json",dict(provenance=provenance,fits=results))
        print("S53 all scientific training stages sealed",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("register","fit"))
    if parser.parse_args().mode=="register":
        register()
    else:
        run()
