"""S50 source-only fit, checkpoint sealing, and held-location evaluation."""
from __future__ import annotations

import argparse
from hashlib import sha256
import math
import os
from pathlib import Path
import sys
from time import perf_counter_ns

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch.nn import functional as F

from audit_packets import DETECTOR, ENVIRONMENTS, PHYSICS, HERE, ROOT, read_json, sha, write_csv, write_json
from prepare_cohort import SOURCE_ROLES, TARGET_ROLES, TX_MODELS
from train_22tx import atomic_torch, cpu_model, exclusive, project_dependencies, restore_rng, rng_state
from cm_lp_fr import archived_build, build_fr, convolution_accounting, shared_hash, stable_seed
from s26_training import learning_rate, setup
from xa.frontends import awgn

sys.path.insert(0,str(ROOT/"research/s42_lora_baselines"))
from siamese import Channel, SpecSiamese, pair_loss, spectrum

ARMS = ("HStem-MHA","CM-LP-FR-MHA","Long-Patch-MHA","Ma-Spec-Siamese")
MA = ARMS[-1]
SEEDS = (5101,5102,5103)
EXPECTED_PARAMETERS = (133690,134190,138346,13935882)
EVAL_BATCH = 128


def build(arm, seed):
    if arm == MA:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            return SpecSiamese().to(memory_format=torch.channels_last)
    if arm == "CM-LP-FR-MHA":
        return build_fr(seed)
    return archived_build({"HStem-MHA":"H0","Long-Patch-MHA":"LP"}[arm],seed)


def pair_views(channel, iq, generator):
    z = torch.complex(iq[:,0],iq[:,1])
    return channel(torch.cat((z,z)),generator)


def logits(model, arm, iq):
    if arm == MA:
        return model(spectrum(torch.complex(iq[:,0],iq[:,1])))[0]
    return model(iq)


def fingerprint():
    paths = project_dependencies() | {HERE/"run_experiment.py",HERE/"audit_packets.py",
                                      HERE/"sync_packets.py",HERE/"prepare_cohort.py",DETECTOR,PHYSICS}
    return {p.relative_to(ROOT).as_posix():sha256(p.read_text(encoding="utf-8").encode()).hexdigest()
            for p in sorted(paths)}


def planned_jobs():
    jobs = []
    for arm, expected in zip(ARMS,EXPECTED_PARAMETERS,strict=True):
        for label in SEEDS:
            seed = stable_seed("S50-OSU-Ma",label)
            model = build(arm,seed)
            params = sum(p.numel() for p in model.parameters())
            if params != expected:
                raise ValueError(f"{arm} has {params} parameters, expected {expected}")
            epochs, batch = (160,32) if arm == MA else (200,64)
            steps = math.ceil(4000/batch)
            tokenizer = None if arm == MA else model.net.embedder.cnn_stem.tokenize
            macs = sum(r["macs"] for r in convolution_accounting(tokenizer)) if tokenizer is not None else None
            jobs.append({"id":f"{arm}__{label}","arm":arm,"seed_label":label,"seed":seed,"train_packets":4000,
                         "validation_packets":400,"batch_unique_packets":batch,"epoch_limit":epochs,
                         "updates_per_epoch":steps,"update_limit":epochs*steps,"parameters":params,
                         "tokenizer_conv_macs":macs,"shared_initial_sha256":shared_hash(model) if tokenizer is not None else None})
    for label in SEEDS:
        paired = [job for job in jobs if job["seed_label"]==label and job["arm"]!=MA]
        if len({j["shared_initial_sha256"] for j in paired}) != 1:
            raise ValueError(f"Shared tokenizer-control parameters differ for seed {label}")
    if [next(j["tokenizer_conv_macs"] for j in jobs if j["arm"]==arm) for arm in ARMS[:3]] != [42467328,42467328,2916352]:
        raise ValueError("Tokenizer MACs differ from the registered architectures")
    return jobs


def verify_cohort(bundle, cohort):
    freeze = read_json(cohort)
    for name,digest in freeze["audit_sha256"].items():
        if sha(bundle/name)!=digest:
            raise ValueError(f"Raw data audit changed: {name}")
    arrays = freeze["packet_arrays"]
    for item in arrays.values():
        if sha(bundle/item["ledger"])!=item["ledger_sha256"]:
            raise ValueError(f"Frozen packet ledger changed: {item['ledger']}")
    return arrays


def register(bundle, status):
    jobs = planned_jobs()
    packet_path = bundle/"S50_PACKET_FREEZE.json"
    if status=="READY_FOR_AUTHOR" and not packet_path.is_file():
        raise FileNotFoundError("Packet freeze must be completed first")
    if status=="READY_FOR_AUTHOR":
        verify_cohort(bundle,packet_path)
    write_json(bundle/"S50_REGISTRATION.json",
              {"status":status,"author_confirmed":False,"protocol":"OSU LoRa cross-location public-protocol replication",
               "cohort_sha256":sha(packet_path) if status=="READY_FOR_AUTHOR" else None,
               "code_sha256":fingerprint(),"jobs":jobs,"maximum_updates":sum(j["update_limit"] for j in jobs),
               "source_select":"minimum unaugmented source validation CE, earliest on exact ties",
               "tokenizers":{"optimizer":"AdamW","lr":1e-3,"weight_decay":5e-4,"schedule":"5-epoch warmup, cosine",
                             "augmentation":"AWGN, 0-50 dB, identical streams across tokenizers",
                             "epochs":200,"same_packet_preprocessing":True},
               "ma":{"initialization":"from scratch","optimization":"Adam 0.0003, source val CE halving after 10 stale epochs, stop after 30",
                     "native_representation":"log-magnitude STFT, 128/64 rectangular, 52 retained bins",
                     "positive_views":"two independent channel draws of the same original I/Q crop",
                     "loss":"classification CE + NT-Xent (0.05)","hard_epoch_limit":160}})


def authorized(bundle, execution):
    registration = bundle/"S50_REGISTRATION.json"
    authority = execution/"S50_AUTHOR_AUTHORIZATION.json"
    if not authority.is_file():
        raise PermissionError("S50 requires separate author authorization")
    authorization = read_json(authority)
    digest = sha(registration)
    if (authorization.get("author_confirmed") is not True or authorization.get("registration_sha256") != digest
            or not authorization.get("author") or not authorization.get("authorized_at")):
        raise PermissionError("Author authorization is missing or points to a different freeze")
    protocol = read_json(registration)
    if protocol["status"] != "READY_FOR_AUTHOR" or protocol["code_sha256"] != fingerprint():
        raise PermissionError("S50 code or registration differs from the frozen version")
    cohort = bundle/"S50_PACKET_FREEZE.json"
    if sha(cohort) != protocol["cohort_sha256"]:
        raise ValueError("The packet cohort changed after registration")
    arrays = verify_cohort(bundle,cohort)
    return protocol["jobs"], arrays, {"registration":digest,"authorization":sha(authority)}


def load_arrays(directory, roles, arrays):
    loaded = {}
    for role in roles:
        entry = arrays[role]
        expected = {"train":4000,"validation":400}.get(role,400)
        path = directory/f"{role}.npz"
        if path.name!=entry["filename"] or expected!=entry["packets"] or sha(path)!=entry["sha256"]:
            raise ValueError(f"Cached packet archive differs from the freeze: {role}")
        with np.load(path,allow_pickle=False) as data:
            x,y = data["x"],data["y"]
        if (x.shape != (expected,2,8192) or y.shape != (expected,) or x.dtype!=np.float32
                or y.dtype!=np.int64 or not np.isfinite(x).all()
                or not np.array_equal(np.bincount(y,minlength=10),np.full(10,expected//10))):
            raise ValueError(f"Malformed cached IQ: {role}")
        loaded[role] = torch.from_numpy(x).cuda(),torch.from_numpy(y).cuda()
    return loaded


def training_loss(model, arm, x, y, noise, channel):
    if arm == MA:
        inputs = spectrum(pair_views(channel,x,noise))
        scores, features = model(inputs)
        return pair_loss(scores,features,y.repeat(2))
    return F.cross_entropy(model(awgn(x,0,50,noise)),y)


@torch.inference_mode()
def predict(model, arm, x):
    model.eval()
    return torch.cat([logits(model,arm,batch) for batch in x.split(EVAL_BATCH)])


def verify_fit(folder, job, provenance):
    result = read_json(folder/"result.json")
    if result["job"] != job or result["provenance"] != provenance:
        raise ValueError(f"Fit provenance mismatch for {job['id']}")
    for filename,digest in result["sealed_sha256"].items():
        if sha(folder/filename) != digest:
            raise ValueError(f"Fit artifact changed: {job['id']}/{filename}")
    if (set(result["sealed_sha256"]) != {"model.pt","history.csv","config.json"}
            or result["status"]!="COMPLETE" or not 0 < result["selected_epoch"] <= result["epochs_completed"]
            or result["updates"]!=result["epochs_completed"]*job["updates_per_epoch"]
            or result["updates"]>job["update_limit"]
            or (job["arm"]!=MA and result["updates"]!=job["update_limit"])):
        raise ValueError(f"Invalid fit completion for {job['id']}")
    return result


def fit(folder, job, arrays, provenance):
    if (folder/"result.json").is_file():
        return verify_fit(folder,job,provenance)
    folder.mkdir(parents=True,exist_ok=True)
    arm, seed = job["arm"], job["seed"]
    setup(seed)
    torch.backends.cudnn.allow_tf32 = False
    model = build(arm,seed)
    if arm!=MA and shared_hash(model)!=job["shared_initial_sha256"]:
        raise ValueError(f"Shared initialization differs for {job['id']}")
    model.cuda()
    (x,y),(vx,vy) = (arrays[role] for role in SOURCE_ROLES)
    batch, epochs, steps = (job[k] for k in ("batch_unique_packets","epoch_limit","updates_per_epoch"))
    if arm == MA:
        channel = Channel("cuda")
        optimizer = torch.optim.Adam(model.parameters(),lr=.0003)
    else:
        channel = None
        optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0005)
    order = torch.Generator(device="cuda").manual_seed(seed)
    noise = torch.Generator(device="cuda").manual_seed(seed+1)
    config = {"job":job,"provenance":provenance,"torch":str(torch.__version__),"cuda":torch.version.cuda,
              "gpu":torch.cuda.get_device_name(),"cudnn":torch.backends.cudnn.version()}
    latest = folder/"resume.pt"
    if latest.is_file():
        saved = torch.load(latest,map_location="cpu",weights_only=True)
        if saved["config"]!=config or read_json(folder/"config.json")!=config:
            raise ValueError(f"Resume differs from registered run: {job['id']}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        restore_rng(saved["rng"],order,noise)
        history, best_model, best_epoch, best_loss = (saved[k] for k in ("history","best_model","best_epoch","best_loss"))
        del saved
    else:
        write_json(folder/"config.json",config)
        history,best_model,best_epoch,best_loss = [],None,0,float("inf")
    for epoch in range(len(history)+1,epochs+1):
        if arm==MA and epoch-1-best_epoch>=30:
            break
        model.train()
        loss_sum = 0.
        for step, ids in enumerate(torch.randperm(len(y),generator=order,device="cuda").split(batch)):
            if arm!=MA:
                optimizer.param_groups[0]["lr"] = learning_rate((epoch-1)*steps+step,steps,epochs)
            loss = training_loss(model,arm,x[ids],y[ids],noise,channel)
            if not torch.isfinite(loss):
                raise ValueError("Training produced nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())*len(ids)
        scores = predict(model,arm,vx)
        loss = float(F.cross_entropy(scores,vy))
        if not math.isfinite(loss):
            raise ValueError("Validation produced nonfinite loss")
        if loss<best_loss:
            best_model,best_epoch,best_loss = cpu_model(model),epoch,loss
        history.append({"epoch":epoch,"training_loss":loss_sum/len(y),"source_validation_ce":loss,
                        "source_validation_accuracy":float((scores.argmax(1)==vy).float().mean()),
                        "learning_rate":optimizer.param_groups[0]["lr"]})
        if arm==MA and epoch>best_epoch and (epoch-best_epoch)%10==0:
            optimizer.param_groups[0]["lr"] *= .5
        atomic_torch(latest,{"config":config,"model":cpu_model(model),"optimizer":optimizer.state_dict(),
                            "rng":rng_state(order,noise),"history":history,"best_model":best_model,
                            "best_epoch":best_epoch,"best_loss":best_loss})
        if epoch==1 or epoch%5==0:
            print(f"{job['id']} epoch {epoch}/{epochs}, source validation CE {loss:.6f}",flush=True)
    write_csv(folder/"history.csv",history)
    atomic_torch(folder/"model.pt",best_model)
    write_json(folder/"result.json",{"status":"COMPLETE","job":job,"provenance":provenance,
                     "selected_epoch":best_epoch,"validation_ce":best_loss,"epochs_completed":len(history),
                     "updates":len(history)*steps,
                     "sealed_sha256":{f:sha(folder/f) for f in ("model.pt","history.csv","config.json")}})
    return verify_fit(folder,job,provenance)


def metrics(scores, labels):
    if not torch.isfinite(scores).all():
        raise ValueError("Evaluation produced nonfinite logits")
    predicted = scores.argmax(1)
    confusion = torch.bincount(10*labels+predicted,minlength=100).view(10,10)
    diagonal = confusion.diag()
    counts = confusion.sum(1)
    per_tx = diagonal/counts
    macro = (2.*diagonal/(counts+confusion.sum(0))).mean()
    return {"accuracy_pct":100*float(per_tx.mean()),"macro_f1_pct":100*float(macro)},confusion.cpu().tolist()


@torch.inference_mode()
def benchmark(model, arm):
    model.eval()
    torch.backends.cudnn.allow_tf32 = False
    rows = []
    for batch in (1,128):
        cpu = torch.randn((batch,2,8192),generator=torch.Generator().manual_seed(5000))
        iq = cpu.cuda()
        for _ in range(12):
            logits(model,arm,iq)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        elapsed = []
        for _ in range(60):
            start = perf_counter_ns()
            logits(model,arm,iq)
            torch.cuda.synchronize()
            elapsed.append((perf_counter_ns()-start)/1e6)
        rows.append({"model":arm,"batch":batch,"hardware":torch.cuda.get_device_name(),"precision":"FP32; TF32 disabled",
                     "p50_ms":float(np.median(elapsed)),"p95_ms":float(np.percentile(elapsed,95)),
                     "packets_per_second":1000*batch/float(np.mean(elapsed)),
                     "torch_peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20})
        del iq
    return rows


def evaluate(root, execution, jobs, arrays, provenance):
    seal = [verify_fit(root/job["id"],job,provenance) for job in jobs]
    write_json(root/"S50_CHECKPOINT_SEAL.json",{"provenance":provenance,"fits":seal})
    target = load_arrays(execution/"target",TARGET_ROLES,arrays)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    all_scores, confusions, summaries, costs, tx_rows, paired = [], {}, [], [], [], []
    environments = dict(zip(TARGET_ROLES,ENVIRONMENTS,strict=True))
    for job in jobs:
        arm = job["arm"]
        model = build(arm,job["seed"])
        model.load_state_dict(torch.load(root/job["id"]/"model.pt",map_location="cpu",weights_only=True))
        model.cuda().eval()
        for role,(x,y) in target.items():
            values, matrix = metrics(predict(model,arm,x),y)
            identity = {"model":arm,"location":role,"environment":environments[role],"seed":job["seed_label"]}
            all_scores.append({**identity,**values})
            for k, row in enumerate(matrix):
                seen = sum(row)
                tx_rows.append({**identity,"tx":k+1,"tx_model":TX_MODELS[k+1],"packets":seen,
                                "correct":row[k],"accuracy_pct":100*row[k]/seen})
            confusions[f"{job['id']}__{role}"] = matrix
        del model
    del target,x,y
    for arm in ARMS:
        job = next(j for j in jobs if j["arm"]==arm)
        model = build(arm,job["seed"])
        model.load_state_dict(torch.load(root/job["id"]/"model.pt",map_location="cpu",weights_only=True))
        model.cuda()
        costs.extend(benchmark(model,arm))
        del model
        for location in TARGET_ROLES:
            rows = [x for x in all_scores if (x["model"],x["location"])==(arm,location)]
            reference = {x["seed"]:x["accuracy_pct"] for x in all_scores if (x["model"],x["location"])==(MA,location)}
            result = {"model":arm,"location":location,"environment":environments[location],"parameters":job["parameters"],
                      "mean_accuracy_difference_vs_local_ma_pp":float(np.mean([r["accuracy_pct"]-reference[r["seed"]] for r in rows]))}
            for key in ("accuracy_pct","macro_f1_pct"):
                scores = [r[key] for r in rows]
                result.update({f"mean_{key}":float(np.mean(scores)),f"sample_sd_{key}":float(np.std(scores,ddof=1))})
            summaries.append(result)
    by_key = {(r["model"],r["location"],r["seed"]):r for r in all_scores}
    hstem = ARMS[0]
    for arm in ARMS[1:]:
        for location in TARGET_ROLES:
            for seed in SEEDS:
                h, control = (by_key[model,location,seed] for model in (hstem,arm))
                paired.append({"control":arm,"location":location,"environment":environments[location],"seed":seed,
                               "hstem_minus_control_accuracy_pp":h["accuracy_pct"]-control["accuracy_pct"],
                               "hstem_minus_control_macro_f1_pp":h["macro_f1_pct"]-control["macro_f1_pct"]})
    write_csv(root/"S50_SITE_PER_SEED.csv",all_scores)
    write_csv(root/"S50_TX_PER_SEED.csv",tx_rows)
    write_csv(root/"S50_PAIRED_DELTAS.csv",paired)
    write_csv(root/"S50_SITE_SUMMARY.csv",summaries)
    write_csv(root/"S50_INFERENCE_COST.csv",costs)
    write_json(root/"S50_CONFUSIONS.json",confusions)


def smoke(bundle):
    jobs = planned_jobs()
    report = []
    generator = torch.Generator(device="cuda").manual_seed(500)
    for arm in ARMS:
        job = next(j for j in jobs if j["arm"]==arm)
        setup(job["seed"])
        model = build(arm,job["seed"]).cuda()
        batch = job["batch_unique_packets"]
        x = torch.randn((batch,2,8192),device="cuda",generator=generator)
        y = torch.arange(batch,device="cuda")%10
        channel = Channel("cuda") if arm==MA else None
        pairs_differ = None
        if channel is not None:
            tracked = []
            def track(z, rng):
                tracked.append(z.clone())
                return channel(z,rng)
            views = pair_views(track,x,generator)
            if not torch.equal(tracked[0][:batch],tracked[0][batch:]):
                raise RuntimeError("Siamese pairs use different input packets")
            pairs_differ = not torch.equal(views[:batch],views[batch:])
            if not pairs_differ:
                raise RuntimeError("Siamese views must use independent channel draws")
        loss = training_loss(model,arm,x,y,generator,channel)
        loss.backward()
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
            raise ValueError(f"Nonfinite or missing gradient for {arm}")
        eval_iq = torch.randn((EVAL_BATCH,2,8192),device="cuda",generator=generator)
        if predict(model,arm,eval_iq).shape!=(EVAL_BATCH,10):
            raise ValueError(f"Incorrect logit shape for {arm}")
        report.append({"model":arm,"parameters":job["parameters"],"finite_forward_and_backward":True,"training_batch":batch,"test_batch":EVAL_BATCH,
                       "independent_same_packet_views":pairs_differ,"tokenizer_conv_macs":job["tokenizer_conv_macs"]})
        del model
    write_json(bundle/"S50_SYNTHETIC_CHECK.json",{"data":"synthetic Gaussian IQ only","models":report,"gpu":torch.cuda.get_device_name()})
    print("S50 synthetic check passed for all four models",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","register","smoke","fit","evaluate"))
    parser.add_argument("--bundle",type=Path,default=HERE)
    parser.add_argument("--execution",type=Path)
    args = parser.parse_args()
    if args.action in ("plan","register"):
        register(args.bundle,"READY_FOR_AUTHOR" if args.action=="register" else "DRAFT_PACKET_FREEZE_PENDING")
        return
    if args.action=="smoke":
        smoke(args.bundle)
        return
    if args.execution is None:
        parser.error("--execution is required for formal work")
    jobs, arrays, provenance = authorized(args.bundle,args.execution)
    root = args.execution/"runs"
    with exclusive(root):
        if args.action=="fit":
            source = load_arrays(args.execution/"source",SOURCE_ROLES,arrays)
            for job in jobs:
                fit(root/job["id"],job,source,provenance)
        else:
            evaluate(root,args.execution,jobs,arrays,provenance)


if __name__=="__main__":
    main()
