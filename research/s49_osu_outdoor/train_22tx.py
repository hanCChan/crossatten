"""Author-gated training, sealing and target evaluation for S49-22TX."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audit import BYTES, CROP, DETECTOR, GUARD, HERE, ROLES, ROOT, candidates, files, module, read_json, sha, write_csv, write_json
from protocol_22tx import GATE, MODELS, SOURCE, authorized, freeze, read_csv
for folder in ("research/s46b_compute_matched_fr","research/hstem_evidence_round3","lib"):
    sys.path.insert(0,str(ROOT/folder))

from cm_lp_fr import archived_build, build_fr, convolution_accounting, shared_hash, stable_seed
from s26_training import learning_rate, setup
from s47_common_band import CommonBandShenCE
from xa.frontends import awgn
from xa.models import ShenCISPipeline

CLASSES = 22
RUNS = "s49_22tx_runs"
SEALED_FILES = ("model.pt", "history.csv", "metrics.json", "run_config.json")


def build(arm, seed):
    if arm == "CM-LP-FR-MHA":
        return build_fr(seed, classes=CLASSES)
    if arm == "Shen-CE-common-band":
        with torch.random.fork_rng(devices=[]):
            # Reuse the established exact common-band forward route.
            model = CommonBandShenCE()
            torch.manual_seed(seed)
            model.encoder = ShenCISPipeline(head="flatten", input_fmax=None, num_classes=CLASSES)
        return model
    if arm in MODELS[:3]:
        model = archived_build({"HStem-MHA":"H0","Long-Patch-MHA":"LP"}[arm], seed)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(stable_seed("S47-common-head",seed))
            model.net.classifier = nn.Linear(64, CLASSES)
        return model
    raise ValueError(f"Unregistered model {arm}")


def data_seed(source,target,seed_label):
    return stable_seed("S49-OSU-Outdoor-DiffTx",source,target,seed_label)


def project_dependencies():
    paths = set()
    for imported in tuple(sys.modules.values()):
        filename = getattr(imported,"__file__",None)
        if not filename:
            continue
        path = Path(filename).resolve()
        if path.is_relative_to(ROOT) and path.suffix == ".py" and path.is_file():
            paths.add(path)
    return paths


@contextmanager
def exclusive(root):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"runner.lock").open("a+b") as stream:
        if stream.seek(0,2)==0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def raw_file(execution, rx, tx):
    root = execution / "outdoor_diff_tx"
    raw, _ = files(root,rx,tx)
    if raw.resolve()!=raw or raw.stat().st_size!=BYTES:
        raise ValueError(f"Unexpected local capture path or length: {rx}/{tx}")
    return raw


def block(raw, rx, tx, bounds, role, journal, expected=None):
    start, stop = bounds[role]
    with raw.open("rb") as stream:
        stream.seek(start*8)
        payload = stream.read((stop-start)*8)
    digest = hashlib.sha256(payload).hexdigest()
    if len(payload)!=(stop-start)*8 or (expected is not None and digest!=expected):
        raise IOError(f"Invalid block for {rx}/TX{tx}/{role}")
    x = np.frombuffer(payload,dtype="<c8")
    if not np.isfinite(x).all():
        raise ValueError(f"Nonfinite IQ for {rx}/TX{tx}/{role}")
    with journal.open("a",encoding="utf-8",newline="\n") as log:
        log.write(json.dumps({"rx":rx,"physical_tx":tx,"role":role,"start_sample":start,
                              "stop_exclusive":stop,"block_sha256":digest})+"\n")
    return x, start


def crop(x, offset, start):
    local = start-offset
    if not 0<=local<=len(x)-CROP-GUARD:
        raise ValueError("Crop or SFD guard escapes its role")
    z = x[local:local+CROP]
    return np.stack((z.real,z.imag))


def source_arrays(execution, root, registration, direction):
    if direction not in ("RX1","RX2"):
        raise ValueError("Unknown source receiver")
    selected = defaultdict(list)
    for row in read_csv(SOURCE):
        if row["rx"]==direction:
            selected[int(row["tx"]),row["role"]].append(row)
    block_manifest = {(r["rx"],int(r["tx"]),r["role"]):r for r in read_csv(HERE/"S49_SOURCE_ACCESS.csv")}
    arrays = []
    for role in ("train","validation"):
        images, labels = [], []
        for tx in registration["physical_tx_ids"]:
            raw = raw_file(execution,direction,tx)
            row = block_manifest[direction,tx,role]
            bounds = registration["source_windows_samples"]
            if list(bounds[role]) != [int(row["start_sample"]),int(row["stop_exclusive"])]:
                raise ValueError("Source window disagrees with the archived block")
            x, offset = block(raw,direction,tx,bounds,role,root/"source_reads.jsonl",row["block_sha256"])
            entries = selected[tx,role]
            for entry in entries:
                if int(entry["label"]) != registration["label_by_tx"][str(tx)]:
                    raise ValueError("Source label mapping mismatch")
                images.append(crop(x,offset,int(entry["start_sample"])))
                labels.append(int(entry["label"]))
            if len(entries) < registration["source_eligibility"][role]:
                raise ValueError("Source coverage dropped below the frozen criterion")
        arrays.append((np.asarray(images,dtype=np.float32),np.asarray(labels,dtype=np.int64)))
    return arrays


def atomic_torch(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state,temp)
    os.replace(temp,path)


def cpu_model(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def rng_state(order, noise):
    name, keys, pos, cached, gaussian = np.random.get_state()
    return {"torch":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state_all(),"python":random.getstate(),
            "numpy":(name,keys.tolist(),pos,cached,gaussian),"order":order.get_state(),"noise":noise.get_state()}


def restore_rng(state, order, noise):
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])
    random.setstate(state["python"])
    name, keys, pos, cached, gaussian = state["numpy"]
    np.random.set_state((name,np.asarray(keys,dtype=np.uint32),pos,cached,gaussian))
    order.set_state(state["order"])
    noise.set_state(state["noise"])


def array_sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def predict(model, x, batch):
    model.eval()
    predictions = [model(x[start:start+batch]) for start in range(0,len(x),batch)]
    return torch.cat(predictions) if predictions else torch.empty((0,CLASSES),device=x.device)


def equal_weights(y):
    counts = torch.bincount(y,minlength=CLASSES)
    if counts.shape != (CLASSES,) or torch.any(counts==0):
        raise ValueError("All 22 classes are required in each source split")
    return len(y)/(CLASSES*counts.float())


def fit(out, job, arrays, recipe, provenance, pause_after=None, trace_all=False):
    """Use one loop for formal and synthetic smoke fits."""
    out.mkdir(parents=True,exist_ok=True)
    latest = out/"resume.pt"
    setup(job["data_seed"])
    model = build(job["model"], job["data_seed"])
    init = shared_hash(model) if job["model"] in MODELS[:3] else None
    params = sum(p.numel() for p in model.parameters())
    if (job["model"] in MODELS[:3] and init!=job["shared_sha256"]) or params!=job["parameters"]:
        raise ValueError("Registered initialization or parameter count does not match the model")
    model.cuda()
    (x,y),(vx,vy) = [(torch.from_numpy(a).cuda(),torch.from_numpy(b).cuda()) for a,b in arrays]
    if len(y)!=job["train_packets"] or len(vy)!=job["validation_packets"]:
        raise ValueError("Source array counts differ from the registered job")
    tw, vw = equal_weights(y),equal_weights(vy)
    batch, epochs = recipe["batch"],recipe["epochs"]
    steps = math.ceil(len(y)/batch)
    if steps*epochs!=job["updates"]:
        raise ValueError("Optimizer update budget mismatch")
    optimizer = torch.optim.AdamW(model.parameters(),lr=recipe["learning_rate"],weight_decay=recipe["weight_decay"])
    order = torch.Generator(device="cuda").manual_seed(job["data_seed"])
    noise = torch.Generator(device="cuda").manual_seed(job["data_seed"]+1)
    config = {"job":job,"recipe":recipe,"provenance":provenance,"shared_initial_sha256":init,
              "torch":str(torch.__version__),"numpy":np.__version__,"cuda":torch.version.cuda,
              "gpu":torch.cuda.get_device_name(),"cublas_workspace":os.environ["CUBLAS_WORKSPACE_CONFIG"]}
    if (out/"run_config.json").exists() and read_json(out/"run_config.json")!=config:
        raise ValueError("Existing run configuration has different code, authorization or runtime")
    write_json(out/"run_config.json",config)

    state = {"epoch":1,"cursor":0,"step":0,"permutation":None,"history":[],
             "best":None,"best_epoch":None,"best_model":None,"loss_sum":0.,"correct":0,"trace":[]}

    def save():
        atomic_torch(latest,{"config":config,"model":cpu_model(model),"optimizer":optimizer.state_dict(),
                             "rng":rng_state(order,noise),"state":state})

    if latest.exists():
        stored = torch.load(latest,map_location="cpu",weights_only=True)
        if stored["config"]!=config:
            raise ValueError("Resume checkpoint provenance changed")
        model.load_state_dict(stored["model"],strict=True)
        optimizer.load_state_dict(stored["optimizer"])
        restore_rng(stored["rng"],order,noise)
        state = stored["state"]
        with (out/"recovery.jsonl").open("a",encoding="utf-8") as stream:
            stream.write(json.dumps({k:state[k] for k in ("epoch","cursor","step")})+"\n")
    else:
        save()

    while state["epoch"]<=epochs:
        model.train()
        if state["permutation"] is None:
            state["permutation"] = torch.randperm(len(y),device="cuda",generator=order).cpu()
        while state["cursor"]<steps:
            start = state["cursor"]*batch
            ids = state["permutation"][start:start+batch].cuda()
            lr = learning_rate(state["step"],steps,epochs)
            optimizer.param_groups[0]["lr"] = lr
            noisy = awgn(x[ids],*recipe["AWGN_snr_db"],noise)
            labels = y[ids]
            if trace_all or state["step"]==0:
                state["trace"].append({"step":state["step"],"batch_size":len(ids),"lr":lr,
                                       "order_sha256":array_sha(ids),"augmented_iq_sha256":array_sha(noisy)})
            logits = model(noisy)
            loss = (F.cross_entropy(logits,labels,reduction="none")*tw[labels]).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite source training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            state["loss_sum"] += float(loss.detach())*len(ids)
            state["correct"] += int((logits.argmax(1)==labels).sum())
            state["cursor"] += 1
            state["step"] += 1
            if state["step"] == pause_after:
                save()
                return "PAUSED"
            if state["cursor"]<steps and state["step"]%recipe["snapshot_interval_updates"]==0:
                save()

        vout = predict(model,vx,recipe["evaluation_batch"])
        ce = float((F.cross_entropy(vout,vy,reduction="none")*vw[vy]).mean())
        if not math.isfinite(ce):
            raise ValueError("Nonfinite source validation loss")
        if state["best"] is None or ce<state["best"]:
            state.update(best=ce,best_epoch=state["epoch"],best_model=cpu_model(model))
        row = {"epoch":state["epoch"],"update":state["step"],"train_weighted_ce":state["loss_sum"]/len(y),
               "train_packet_accuracy":state["correct"]/len(y),"source_val_tx_equal_ce":ce,
               "source_val_tx_equal_accuracy":float(((vout.argmax(1)==vy)*vw[vy]).mean()),
               "lr":optimizer.param_groups[0]["lr"]}
        state["history"].append(row)
        state.update(epoch=state["epoch"]+1,cursor=0,permutation=None,loss_sum=0.,correct=0)
        save()
        if row["epoch"]==1 or row["epoch"]%5==0:
            print(f"{job['id']} epoch {row['epoch']}/{epochs}, source CE {ce:.5f}",flush=True)
    if state["step"]!=job["updates"]:
        raise ValueError("Fit end did not match the registered update count")
    write_csv(out/"history.csv",state["history"])
    atomic_torch(out/"model.pt",state["best_model"])
    write_json(out/"metrics.json",{"status":"COMPLETE","job":job,"provenance":provenance,"steps":state["step"],
               "selected_epoch":state["best_epoch"],"source_val_tx_equal_ce":state["best"],
               "model_sha256":sha(out/"model.pt"),"history_sha256":sha(out/"history.csv"),"trace":state["trace"]})
    return "COMPLETE"


def completed_job(folder, job, recipe, provenance):
    if any(not (folder/leaf).is_file() for leaf in SEALED_FILES):
        raise PermissionError(f"Missing completed fit artifacts for {job['id']}")
    metrics, config = (read_json(folder/file) for file in ("metrics.json","run_config.json"))
    if (metrics["status"]!="COMPLETE" or metrics["job"]!=job or metrics["steps"]!=job["updates"] or
            metrics["provenance"]!=provenance or config["provenance"]!=provenance or config["job"]!=job or
            config["recipe"]!=recipe):
        raise ValueError(f"Invalid completed fit provenance: {job['id']}")
    hist = read_csv(folder/"history.csv")
    if (len(hist)!=recipe["epochs"] or int(hist[-1]["update"])!=job["updates"] or
            int(min(hist,key=lambda r:float(r["source_val_tx_equal_ce"]))["epoch"])!=metrics["selected_epoch"]):
        raise ValueError(f"Completed fit does not satisfy source checkpoint selection: {job['id']}")
    digests = {f:sha(folder/f) for f in SEALED_FILES}
    if metrics["model_sha256"]!=digests["model.pt"] or metrics["history_sha256"]!=digests["history.csv"]:
        raise ValueError("Fit artifact hash mismatch")
    return digests


def complete_files(root, reg, provenance):
    jobs = reg["jobs"]
    if len(jobs)!=24 or len({j["id"] for j in jobs})!=24 or sum(j["updates"] for j in jobs)!=55_200:
        raise ValueError("The seal requires the frozen 24-fit matrix")
    return {job["id"]:completed_job(root/job["id"],job,reg["recipe"],provenance) for job in jobs}


def verified_seal(root, reg, provenance):
    path = root/"seal.json"
    if not path.is_file():
        raise PermissionError("Target IQ requires the verified 24-fit seal")
    seal = read_json(path)
    if seal["provenance"]!=provenance or seal["jobs"]!=complete_files(root,reg,provenance):
        raise ValueError("Fit artifacts no longer match their seal")
    return sha(path)


def target_cohort(execution, root, reg, provenance):
    sealed_sha = verified_seal(root,reg,provenance)
    records = {(r["rx"],int(r["tx"])):r["raw_sha256"] for r in read_csv(HERE/"S49_DOWNLOAD_MANIFEST.csv")}
    detector = module("s49_target_detector",DETECTOR)
    cohorts, manifest = {}, []
    for rx in ("RX1","RX2"):
        imgs, labels = [], []
        for tx in reg["physical_tx_ids"]:
            raw = raw_file(execution,rx,tx)
            if sha(raw)!=records[rx,tx]:
                raise ValueError(f"Target capture SHA-256 changed: {rx}/TX{tx}")
            x, offset = block(raw,rx,tx,reg["source_windows_samples"],"target",root/"target_reads.jsonl")
            found, rejected = candidates(detector,x,offset)
            label = reg["label_by_tx"][str(tx)]
            imgs.extend(crop(x,offset,r["start"]) for r in found)
            labels.extend([label]*len(found))
            manifest.append({"rx":rx,"physical_tx":tx,"label":label,"records":found,
                             "rejections":rejected,"below_coverage":len(found)<reg["target_low_coverage_below"]})
        cohorts[rx] = (np.asarray(imgs,dtype=np.float32).reshape(-1,2,CROP),np.asarray(labels,dtype=np.int64))
    write_json(root/"target_cohort.json",{"seal_sha256":sealed_sha,"records":manifest})
    return sealed_sha,cohorts


def score(logits, y, physical_ids, threshold):
    finite = torch.isfinite(logits).all(1).cpu().numpy()
    labels = logits.argmax(1).cpu().numpy()
    labels[~finite]=CLASSES
    confusion = np.bincount(y*(CLASSES+1)+labels,minlength=CLASSES*(CLASSES+1)).reshape(CLASSES,CLASSES+1)
    counts = confusion.sum(1)
    tp = confusion.diagonal()
    per_tx = [{"physical_tx":tx,"count":int(counts[k]),"correct":int(tp[k]),
               "accuracy":float(tp[k]/counts[k]) if counts[k] else None,
               "low_coverage":bool(counts[k]<threshold)} for k,tx in enumerate(physical_ids)]
    complete = bool(counts.min()>0)
    return {"eligible_packets":int(len(y)),"nonfinite_predictions_counted_wrong":int((~finite).sum()),
            "missing_tx":[r["physical_tx"] for r in per_tx if not r["count"]],"per_tx":per_tx,
            "packet_accuracy":float(tp.sum()/len(y)) if len(y) else None,
            "tx_equal_accuracy":float((tp/counts).mean()) if complete else None,
            "macro_f1":float((2*tp/(counts+confusion[:,:CLASSES].sum(0))).mean()) if complete else None,
            "confusion_with_nonfinite_prediction_column":confusion.tolist()}


def report(execution, root, reg, provenance):
    seal_sha,cohorts = target_cohort(execution,root,reg,provenance)
    summaries = []
    for job in reg["jobs"]:
        setup(job["data_seed"])
        model = build(job["model"],job["data_seed"]).cuda()
        weights = torch.load(root/job["id"]/"model.pt",map_location="cpu",weights_only=True)
        model.load_state_dict(weights,strict=True)
        x,y = cohorts[job["target"]]
        logits = predict(model,torch.from_numpy(x).cuda(),reg["recipe"]["evaluation_batch"])
        summaries.append({"job":job,**score(logits,y,reg["physical_tx_ids"],reg["target_low_coverage_below"])})
    effects = []
    contrasts = defaultdict(dict)
    for result in summaries:
        j = result["job"]
        contrasts[j["source"],j["target"],j["seed_label"]][j["model"]] = result["tx_equal_accuracy"]
    for (source,target,seed), gains in contrasts.items():
        h = gains["HStem-MHA"]
        for other in MODELS[1:]:
            b = gains[other]
            effects.append({"source":source,"target":target,"seed_label":seed,"model":other,
                            "hstem_gain_pp":100*(h-b) if h is not None and b is not None else None})
    fields = defaultdict(list)
    for row in effects:
        fields[row["source"],row["target"],row["model"]].append(row["hstem_gain_pp"])
    direction = [{"source":a,"target":b,"model":m,"paired_mean_pp":sum(v)/len(v) if None not in v else None}
                 for (a,b,m),v in fields.items()]
    overall = {}
    for arm in MODELS[1:]:
        means = [d["paired_mean_pp"] for d in direction if d["model"]==arm]
        overall[arm] = sum(means)/len(means) if None not in means else None
    write_json(root/"target_results.json",{"seal_sha256":seal_sha,"per_fit":summaries,"effects":effects,
                                         "directional_effects":direction,"equal_direction_mean_pp":overall})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command",required=True)
    subs.add_parser("freeze")
    for name in ("train","seal","report"):
        sub = subs.add_parser(name)
        sub.add_argument("--execution",type=Path,required=True)
        if name=="train":
            sub.add_argument("--job",help="Run or resume only the given registered job ID")
    a = parser.parse_args()
    if a.command=="freeze":
        freeze(project_dependencies())
        return
    execution = a.execution.resolve()
    reg,provenance = authorized(execution)
    root = execution/RUNS
    with exclusive(root):
        if a.command=="seal":
            data = {"provenance":provenance,"jobs":complete_files(root,reg,provenance)}
            if (root/"seal.json").exists() and read_json(root/"seal.json")!=data:
                raise ValueError("A different seal already exists")
            write_json(root/"seal.json",data)
            print(f"Sealed 24 fits: {sha(root/'seal.json')}")
        elif a.command=="report":
            report(execution,root,reg,provenance)
        else:
            if (root/"seal.json").exists():
                raise PermissionError("Sealed fits cannot be reopened for training")
            jobs = [j for j in reg["jobs"] if a.job in (None,j["id"])]
            if not jobs:
                raise ValueError("Unknown job ID")
            source = None
            for job in jobs:
                folder = root/job["id"]
                if (folder/"metrics.json").exists():
                    completed_job(folder,job,reg["recipe"],provenance)
                    continue
                if source!=job["source"]:
                    source = job["source"]
                    arrays = source_arrays(execution,root,reg,source)
                fit(folder,job,arrays,reg["recipe"],provenance)


if __name__ == "__main__":
    main()
