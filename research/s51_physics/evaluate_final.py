"""Evaluate all nine sealed S51-C models on frozen S50 packets."""
from collections import Counter
from statistics import mean
import gzip
import csv

import numpy as np
from physical import ARMS, HERE, MA, SWEEP, torch, F, centroids, logits_features, rotate
from cohort import BASE, OUT, PUB, SITES, ledgers, verified_arrays, sealed_jobs
from train_final import FINAL, protocol
from run_experiment import (benchmark, build, load_arrays, metrics, predict, read_json,
                            verify_fit, write_csv, write_json)
from diagnose import features, margin

RESULTS = PUB / "final"
CFO = tuple(int(s.split("_")[1]) for s in SWEEP if s.startswith("cfo_"))
ENV = ("room","outdoor","office")


def final_seal():
    jobs, provenance = protocol(verified_arrays())
    seal = read_json(FINAL/"S51_C_CHECKPOINT_SEAL.json")
    if seal["provenance"] != provenance:
        raise ValueError("Final seal provenance differs")
    fits = [verify_fit(FINAL/job["id"],job,provenance) for job in jobs]
    if fits != seal["fits"] or len(fits)!=9:
        raise ValueError("Incomplete or inconsistent final seal")
    return jobs,fits


def baseline_predictions():
    path = HERE.parent/"s50_osu_ma/results/S50_DIAGNOSTIC_PREDICTIONS.csv"
    with path.open(encoding="utf-8",newline="") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {}
    for row in rows:
        key = row["model"],int(row["seed"]),row["location"]
        indexed.setdefault(key,[]).append(row)
    if len(rows)!=14400 or len(indexed)!=36:
        raise ValueError("Incomplete S50 prediction reference")
    return indexed


@torch.inference_mode()
def evaluate():
    jobs,fits = final_seal()
    RESULTS.mkdir(parents=True,exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    target = load_arrays(BASE/"target",SITES,verified_arrays())
    ledger = {site:ledgers((site,)) for site in SITES}
    old = baseline_predictions()
    all_metrics,per_tx,flips,confusions,costs = [],[],[],{},[]
    predicted_rows = []
    for job in jobs:
        arm,seed = job["arm"],job["seed_label"]
        model = build(arm,job["seed"]).cuda().eval()
        model.load_state_dict(torch.load(FINAL/job["id"]/"model.pt",map_location="cpu",weights_only=True))
        for site,env in zip(SITES,ENV,strict=True):
            x,y = target[site]
            scores = predict(model,arm,x)
            values,matrix = metrics(scores,y)
            ident = dict(model=arm,seed=seed,location=site,environment=env)
            all_metrics.append(dict(**ident,**values))
            confusions[job["id"]+"__"+site] = matrix
            guesses = scores.argmax(1).tolist()
            truth = y.tolist()
            previous = old[arm,seed,site]
            for i,(tx,guess,entry,before) in enumerate(zip(truth,guesses,ledger[site],previous,strict=True)):
                if (int(entry["tx"])!=tx+1 or entry["iq_sha256"]!=before["iq_sha256"]
                        or int(before["tx"])!=tx+1):
                    raise ValueError("Prediction row identity changed")
                predicted_rows.append(dict(**ident,packet_index=i,iq_sha256=entry["iq_sha256"],tx=tx+1,
                                           pred_tx=guess+1,correct=int(tx==guess),old_pred_tx=int(before["pred_tx"]),
                                           old_correct=int(before["correct"])))
            for tx in range(10):
                row = matrix[tx]
                per_tx.append(dict(**ident,tx=tx+1,packets=sum(row),correct=row[tx],
                                   accuracy_pct=100*row[tx]/sum(row)))
            for tx in (None,*range(1,11)):
                rows = [r for r in predicted_rows if all(r[k]==v for k,v in ident.items())
                        and (tx is None or r["tx"]==tx)]
                flips.append(dict(**ident,tx="all" if tx is None else tx,n=len(rows),
                                  old_correct=sum(r["old_correct"] for r in rows),new_correct=sum(r["correct"] for r in rows),
                                  wrong_to_correct=sum(not r["old_correct"] and r["correct"] for r in rows),
                                  correct_to_wrong=sum(r["old_correct"] and not r["correct"] for r in rows),
                                  changed_prediction=sum(r["pred_tx"]!=r["old_pred_tx"] for r in rows)))
        del model
        print("Unified evaluation",job["id"],flush=True)
    del target,x,y,scores
    torch.cuda.empty_cache()
    # The source-independent efficiency sweep follows prediction evaluation, GPU sequentially.
    reference_jobs = list(sealed_jobs())
    for arm in ARMS:
        job = next(j for j in (reference_jobs if arm==MA else jobs) if j["arm"]==arm)
        model = build(arm,job["seed"]).cuda().eval()
        folder = BASE/"runs" if arm==MA else FINAL
        model.load_state_dict(torch.load(folder/job["id"]/"model.pt",map_location="cpu",weights_only=True))
        costs.extend(benchmark(model,arm))
        del model
        torch.cuda.empty_cache()
    write_csv(RESULTS/"S51_C_SITE_PER_SEED.csv",all_metrics)
    write_csv(RESULTS/"S51_C_TX_PER_SEED.csv",per_tx)
    write_csv(RESULTS/"S51_C_ERROR_FLIPS.csv",flips)
    write_csv(RESULTS/"S51_C_PREDICTIONS.csv",predicted_rows)
    write_json(RESULTS/"S51_C_CONFUSIONS.json",confusions)
    write_csv(RESULTS/"S51_C_INFERENCE.csv",costs)


@torch.inference_mode()
def cfo_sweep():
    jobs,_ = final_seal()
    jobs = [j for j in jobs if j["arm"]==ARMS[0]]
    # Match S51-A's source validation and three site populations, and same source centers.
    roles = ("validation",*SITES)
    target = load_arrays(BASE/"target",SITES,verified_arrays())
    source = load_arrays(BASE/"source",("train","validation"),verified_arrays())
    populations = dict(validation=source["validation"],**target)
    ledger = {r:ledgers((r,)) for r in roles}
    summaries = []
    per_tx = []
    for job in jobs:
        model = build(job["arm"],job["seed"]).cuda().eval()
        model.load_state_dict(torch.load(FINAL/job["id"]/"model.pt",weights_only=True,map_location="cpu"))
        sx,sy = source["train"]
        _,sf = features(model,job["arm"],sx)
        centers = centroids(F.normalize(sf),sy)
        distances = torch.cdist(centers,centers)
        distances.fill_diagonal_(float("inf"))
        nearest = distances.min(1).values
        path = FINAL/(job["id"]+"_cfo.csv.gz")
        temp = path.with_suffix(".tmp.gz")
        with gzip.open(temp,"wt",encoding="utf-8",newline="",compresslevel=4) as stream:
            writer = csv.writer(stream,lineterminator="\n")
            writer.writerow(("site","intervention","packet_index","tx","clean_prediction","prediction",
                             "clean_margin","margin","feature_drift","source_separation"))
            for role,(x,y) in populations.items():
                clean,z0 = features(model,job["arm"],x)
                pred0 = clean.argmax(1)
                norm0 = F.normalize(z0)
                m0 = margin(clean,y)
                for hz in (0,*CFO):
                    kind = "clean" if hz==0 else f"cfo_{hz}"
                    if hz:
                        logits,z = features(model,job["arm"],rotate(x,hz,0))
                        z = F.normalize(z)
                    else:
                        logits,z = clean,norm0
                    pred = logits.argmax(1)
                    m = margin(logits,y)
                    drift = (z-norm0).norm(dim=1)
                    sep = nearest[y]
                    correct,before = pred==y,pred0==y
                    for tx in (None,*range(10)):
                        mask = torch.ones_like(before) if tx is None else y==tx
                        common = mask & before
                        row = dict(model=job["arm"],seed=job["seed_label"],site=role,intervention=kind,hz=hz,
                                   tx="all" if tx is None else tx+1,n=int(mask.sum()),correct=int(correct[mask].sum()),
                                   accuracy_pct=100*float(correct[mask].float().mean()),
                                   clean_correct=int(common.sum()),new_errors=int((common & ~correct).sum()),
                                   recovered=int((mask & ~before & correct).sum()),
                                   changed_prediction=int((mask & (pred!=pred0)).sum()),
                                   mean_margin=float(m[mask].mean()),margin_change=float((m-m0)[mask].mean()),
                                   mean_feature_drift=float(drift[mask].mean()),
                                   mean_source_separation=float(sep[mask].mean()),
                                   drift_to_separation=float((drift[mask]/sep[mask]).mean()),
                                   drift_exceeds_separation_pct=100*float((drift[mask]>sep[mask]).float().mean()))
                        (summaries if tx is None else per_tx).append(row)
                    columns = [a.cpu().tolist() for a in (y+1,pred0+1,pred+1,m0,m,drift,sep)]
                    writer.writerows((role,kind,i,*values) for i,values in enumerate(zip(*columns)))
        temp.replace(path)
        print("Post-training CFO sweep",job["id"],flush=True)
        del model
    write_csv(RESULTS/"S51_C_CFO_PER_SEED.csv",summaries)
    write_csv(RESULTS/"S51_C_CFO_PER_TX.csv",per_tx)


if __name__=="__main__":
    evaluate()
    cfo_sweep()
