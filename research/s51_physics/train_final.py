"""Source-only S51-C training using the frozen A2 recipe and S50 selection."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import argparse
import math

from physical import HERE, torch, F, ARMS, MA, Channel, augmented_views, generator, logits_features
from cohort import BASE, BUNDLE, OUT, PUB, SOURCE, verified_arrays
from run_experiment import (atomic_torch, build, cpu_model, exclusive, learning_rate,
                            load_arrays, predict, read_json, rng_state, restore_rng,
                            setup, sha, shared_hash, stable_seed, verify_fit, write_csv, write_json)

FINAL = OUT / "final"
RECIPE = PUB / "S51_SELECTED_RECIPE.json"


def protocol(arrays):
    recipe = read_json(RECIPE)
    registration = BUNDLE / "S50_REGISTRATION.json"
    bindings = {
        PUB / "S51_B_DECISION.json": "decision_sha256",
        PUB / "S51_B_REGISTRATION.json": "screening_registration_sha256",
        registration: "s50_registration_sha256",
        BUNDLE / "S50_PACKET_FREEZE.json": "packet_freeze_sha256",
        HERE / "physical.py": "training_augmentation_code_sha256",
    }
    if any(sha(p) != recipe[k] for p,k in bindings.items()):
        raise ValueError("Selected recipe no longer matches frozen evidence")
    jobs = [job for job in read_json(registration)["jobs"] if job["arm"] != MA]
    if (jobs != recipe["jobs"] or len(jobs)!=9 or recipe["status"]!="SOURCE_SELECTED"
            or (recipe["selected"],recipe["additional_cfo_bound_hz"],recipe["views_per_original"],recipe["consistency"])
              != ("A2",150,2,"disabled")
            or read_json(PUB/"S51_B_DECISION.json")["selected"]!="A2"
            or sum(job["update_limit"] for job in jobs)!=113400
            or sum(2*job["train_packets"]*job["epoch_limit"] for job in jobs)!=14400000):
        raise ValueError("Invalid final training matrix or A2 policy")
    info = {"selected_recipe_sha256":sha(RECIPE),"runner_sha256":sha(Path(__file__)),
            "source_npz_sha256":{r:arrays[r]["sha256"] for r in SOURCE}}
    return jobs,info


def initialize(job):
    seed = job["seed"]
    setup(seed)
    torch.backends.cudnn.allow_tf32 = False
    model = build(job["arm"],seed)
    if (sum(p.numel() for p in model.parameters()) != job["parameters"]
            or shared_hash(model) != job["shared_initial_sha256"]):
        raise ValueError(f"Architecture or shared initialization mismatch for {job['id']}")
    model.cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0005)
    return model,opt,generator(seed),generator(seed+1)


def train_epoch(model,opt,order,channel,job,epoch,x,y):
    model.train()
    seed = job["seed"]
    streams = [generator(stable_seed("S51-view",seed,epoch,n)) for n in range(3)]
    batch = job["batch_unique_packets"]
    steps = job["updates_per_epoch"]
    indices = torch.randperm(len(y),generator=order,device="cuda").split(batch)
    if len(indices)!=steps:
        raise ValueError("Source packet count changed")
    total = torch.zeros((),device="cuda")
    for step,ids in enumerate(indices):
        opt.param_groups[0]["lr"]=learning_rate((epoch-1)*steps+step,steps,job["epoch_limit"])
        views = augmented_views(x[ids],"A2",150,channel,streams)
        loss = F.cross_entropy(model(views),y[ids].repeat(2))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        total += loss.detach()*len(ids)
    value = float(total/len(y))
    if not math.isfinite(value):
        raise ValueError("Nonfinite training loss")
    return value


def state_dict(cfg,model,opt,order,spare,**progress):
    return dict(config=cfg,model=cpu_model(model),optimizer=opt.state_dict(),
                rng=rng_state(order,spare),**progress)


def load_resume(path,cfg,model,opt,order,spare):
    saved = torch.load(path,map_location="cpu",weights_only=True)
    if saved["config"]!=cfg:
        raise ValueError("S51-C resume configuration differs")
    model.load_state_dict(saved["model"])
    opt.load_state_dict(saved["optimizer"])
    restore_rng(saved["rng"],order,spare)
    return saved


def fit(folder,job,arrays,provenance):
    if (folder/"result.json").is_file():
        return verify_fit(folder,job,provenance)
    folder.mkdir(parents=True,exist_ok=True)
    cfg = dict(job=job,provenance=provenance,torch=str(torch.__version__),cuda=torch.version.cuda,
               cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(),strategy="A2")
    model,opt,order,spare = initialize(job)
    (x,y),(vx,vy) = [arrays[r] for r in SOURCE]
    channel = Channel("cuda")
    latest = folder/"resume.pt"
    if latest.is_file():
        if read_json(folder/"config.json")!=cfg:
            raise ValueError("Training configuration changed")
        saved = load_resume(latest,cfg,model,opt,order,spare)
        history,best,best_epoch,best_ce = [saved[k] for k in ("history","best","best_epoch","best_ce")]
        del saved
    else:
        write_json(folder/"config.json",cfg)
        history,best,best_epoch,best_ce = [],None,0,float("inf")
    for epoch in range(len(history)+1,job["epoch_limit"]+1):
        train_loss = train_epoch(model,opt,order,channel,job,epoch,x,y)
        logits = predict(model,job["arm"],vx)
        ce = float(F.cross_entropy(logits,vy))
        if not math.isfinite(ce):
            raise ValueError("Nonfinite source validation cross entropy")
        if ce<best_ce:
            best,best_epoch,best_ce = cpu_model(model),epoch,ce
        history.append(dict(epoch=epoch,training_loss=train_loss,source_validation_ce=ce,
                            source_validation_accuracy=float((logits.argmax(1)==vy).float().mean()),
                            learning_rate=opt.param_groups[0]["lr"]))
        atomic_torch(latest,state_dict(cfg,model,opt,order,spare,history=history,best=best,
                                      best_epoch=best_epoch,best_ce=best_ce))
        if epoch==1 or epoch%10==0:
            print(f"{job['id']} epoch {epoch}/200, source CE {ce:.6f}, best epoch {best_epoch}",flush=True)
    write_csv(folder/"history.csv",history)
    atomic_torch(folder/"model.pt",best)
    seal = dict(status="COMPLETE",job=job,provenance=provenance,selected_epoch=best_epoch,
                validation_ce=best_ce,epochs_completed=len(history),updates=len(history)*job["updates_per_epoch"],
                training_views=2*len(y)*len(history),sealed_sha256={n:sha(folder/n) for n in ("model.pt","history.csv","config.json")})
    write_json(folder/"result.json",seal)
    print(f"SEALED {job['id']}, selected epoch {best_epoch}",flush=True)
    return verify_fit(folder,job,provenance)


def check(jobs,provenance):
    x = torch.randn((4,2,8192),generator=generator(51001),device="cuda")
    y = torch.arange(len(x),device="cuda")
    test = dict(provenance=provenance,strategy="A2")
    channel = Channel("cuda")
    first = [next(j for j in jobs if j["arm"]==arm) for arm in ARMS[:3]]
    augmentations = []
    for job in first:
        model,opt,order,spare = initialize(job)
        streams = [generator(stable_seed("S51-view",job["seed"],1,n)) for n in range(3)]
        views = augmented_views(x,"A2",150,channel,streams)
        if torch.equal(*views.chunk(2)):
            raise ValueError("Same-packet views must use independent augmentation")
        augmentations.append(views)
        logits,z = logits_features(model,job["arm"],views)
        if logits.shape!=(8,10) or z.shape!=(8,64):
            raise ValueError("Unexpected feature or logit shape")
        F.cross_entropy(logits,y.repeat(2)).backward()
        if not all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()):
            raise ValueError("Missing or nonfinite gradients")
    if not all(torch.equal(augmentations[0],a) for a in augmentations[1:]):
        raise ValueError("Augmentations differ across paired models")
    job = {**first[0],"batch_unique_packets":2,"updates_per_epoch":2}
    model,opt,order,spare = initialize(job)
    train_epoch(model,opt,order,channel,job,1,x,y)
    path = FINAL/"smoke_state.pt"
    atomic_torch(path,state_dict(test,model,opt,order,spare))
    expected_loss = train_epoch(model,opt,order,channel,job,2,x,y)
    expected = cpu_model(model)
    model,opt,order,spare = initialize(job)
    load_resume(path,test,model,opt,order,spare)
    actual_loss = train_epoch(model,opt,order,channel,job,2,x,y)
    if expected_loss!=actual_loss or any(not torch.equal(v,cpu) for v,cpu in
                                        zip(expected.values(),cpu_model(model).values(),strict=True)):
        raise ValueError("Restart diverged from continuous fit")
    write_json(FINAL/"S51_C_ENTRY_CHECK.json",dict(torch=str(torch.__version__),
               models=[j["arm"] for j in first],paired_equal_augmentation=True,independent_paired_views=True,
               finite_gradients=True,epoch_resume_bit_exact=True,provenance=provenance))
    print("S51-C entry checked: model parameters, gradients, paired RNG, and exact checkpoint restart",flush=True)


def run(smoke_only):
    arrays = verified_arrays()
    jobs,provenance = protocol(arrays)
    with exclusive(FINAL):
        check(jobs,provenance)
        if smoke_only:
            return
        identity = FINAL/"S51_C_EXECUTION.json"
        record = dict(provenance=provenance,training_updates=113400,training_views=14400000,
                      author_instruction="S51-C request based on d7c72ae; execute all nine registered A2 jobs")
        if identity.exists():
            declared = read_json(identity)
            if any(declared[k]!=v for k,v in record.items()):
                raise ValueError("Existing S51-C execution uses a different recipe")
        else:
            write_json(identity,dict(**record,started_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")))
        source = load_arrays(BASE/"source",SOURCE,arrays)
        print(f"Starting S51-C on {torch.cuda.get_device_name()}, fixed source only",flush=True)
        for job in jobs:
            fit(FINAL/job["id"],job,source,provenance)
        fits = [verify_fit(FINAL/j["id"],j,provenance) for j in jobs]
        if (sum(f["updates"] for f in fits),sum(f["training_views"] for f in fits))!=(113400,14400000):
            raise ValueError("Actual budget differs from registration")
        write_json(FINAL/"S51_C_CHECKPOINT_SEAL.json",dict(provenance=provenance,fits=fits))
        print("All 9 S51-C checkpoints sealed",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-only",action="store_true")
    run(parser.parse_args().smoke_only)
