"""Frozen-model counterfactuals. No selection dependency on these target outputs."""
import csv
import gzip
from collections import defaultdict
from statistics import median

from physical import (ARMS, HERE, MA, SWEEP, Channel, F, FS, centroids, complex_iq, generator,
                      intervene, logits_features, torch)
from cohort import (BASE, BUNDLE, OUT, PUB, SITES, SOURCE, context, iq_arrays, ledgers,
                    read_csv, sealed_jobs, verified_arrays)
from run_experiment import build, read_json, setup, stable_seed, write_csv, write_json


def identity(rows_by_role):
    meta={r["relative_record"]:r for r in read_csv(BUNDLE/"S50_RECORDS.csv")}
    duplicates={r["path"] for r in read_csv(BUNDLE/"S50_DUPLICATE_RECORDS.csv") if r["decision"]=="exclude"}
    output=[]
    for role,rows in rows_by_role.items():
        grouped=defaultdict(list)
        for r in rows:
            grouped[r["relative_record"]].append(r)
        for name,items in grouped.items():
            m=meta[name]
            if (name in duplicates or any(i["raw_sha256"]!=m["sha256"] or i["tx"]!=m["tx_id"] for i in items)):
                raise ValueError("Identity conflict in active cohort")
            output.append(dict(role=role,record=name,tx=int(m["tx_id"]),model=m["tx_model"],date=m["date"],
                               raw_sha256=m["sha256"],meta_sha256=m["metadata_sha256"],packets=len(items),
                               median_cfo_hz=median(float(i["cfo_hz"]) for i in items),
                               median_abs_timing_samples=median(abs(float(i["refined_residual_samples"])) for i in items)))
    write_csv(PUB/"S51_RECORD_IDENTITY.csv",output)


def energy(x,y,role):
    z=complex_iq(x)
    fft=torch.fft.fft(z).abs().square()
    f=torch.fft.fftfreq(z.shape[-1],d=1/FS,device=x.device)
    inner=(f.abs()<=62500.)
    # Nominal rectangular passband using Ma's 52 bin centers, with half-bin boundaries.
    width=FS/128
    ma=(f>=(-26.5*width)) & (f<(25.5*width))
    fractions=torch.stack([fft[:,mask].sum(1)/fft.sum(1) for mask in (inner,ma & ~inner,~ma)],1)
    rows=[]
    for tx in range(10):
        values=fractions[y==tx].mean(0).tolist()
        rows.append(dict(role=role,tx=tx+1,packets=int((y==tx).sum()),true_ib_fraction=values[0],
                         ma_nominal_extra_fraction=values[1],outside_both_fraction=values[2]))
    return rows


@torch.inference_mode()
def features(model,arm,x):
    pairs=[logits_features(model,arm,b) for b in x.split(64)]
    return tuple(torch.cat(a) for a in zip(*pairs))


def margin(scores,y):
    other=scores.masked_fill(F.one_hot(y,10).bool(),-float("inf")).amax(1)
    return scores.gather(1,y[:,None]).flatten()-other


@torch.inference_mode()
def diagnose():
    OUT.mkdir(exist_ok=True,parents=True)
    PUB.mkdir(exist_ok=True,parents=True)
    setup(5151)
    torch.backends.cudnn.allow_tf32=False
    roles=("validation",*SITES)
    rows_by_role={role:ledgers((role,)) for role in ("train",*roles)}
    identity(rows_by_role)
    arrays={r:iq_arrays((r,)) for r in rows_by_role}
    edge={r:context((r,)) for r in roles}
    write_csv(PUB/"S51_SPECTRAL_ENERGY.csv",[a for r,(x,y) in arrays.items() for a in energy(x,y,r)])
    frozen=read_json(BASE/"runs/S50_CONFUSIONS.json")
    channel=Channel("cuda")
    details=[]
    all_seeds=[]
    channel_indices={role:i for i,role in enumerate(roles)}
    jobs=list(sealed_jobs())
    register=dict(seal=__import__("cohort").sha(BASE/"runs/S50_CHECKPOINT_SEAL.json"),sweep=list(SWEEP),
                  populations=list(roles),prototype_reference="4000 clean S50 train packets; mean unit-normalized features per TX",
                  feature="unit-normalized pooled feature (Ma: native 256-dimensional embedding); own-model Euclidean scale",
                  decision_margin="raw true-class logit minus highest competing logit; within-model change",
                  physical_seed="same per-packet draws for every frozen model and fit seed")
    write_json(PUB/"S51_A_PROTOCOL.json",register)
    for job in jobs:
        arm=job["arm"]
        model=build(arm,job["seed"]).cuda().eval()
        model.load_state_dict(torch.load(BASE/"runs"/job["id"]/"model.pt",weights_only=True,map_location="cpu"))
        sx,sy=arrays["train"]
        _,sf=features(model,arm,sx)
        centers=centroids(F.normalize(sf),sy)
        distances=torch.cdist(centers,centers)
        distances.fill_diagonal_(float("inf"))
        nearest=distances.min(1).values
        if not (nearest>0).all():
            raise ValueError("Degenerate source class centers")
        path=OUT/(job["id"]+"_interventions.csv.gz")
        with gzip.open(path.with_suffix(".tmp.gz"),"wt",encoding="utf-8",newline="",compresslevel=4) as file:
            writer=csv.writer(file,lineterminator="\n")
            writer.writerow(("site","intervention","packet_index","tx","clean_prediction","prediction","clean_margin","margin","feature_drift","source_separation"))
            for role in roles:
                x,y=arrays[role]
                clean,z0=features(model,arm,x)
                prediction0=clean.argmax(1)
                z0=F.normalize(z0)
                baseline_margin=margin(clean,y)
                if role in SITES:
                    cm=torch.bincount(10*y+prediction0,minlength=100).view(10,10).tolist()
                    if cm!=frozen[job["id"]+"__"+role]:
                        raise ValueError("Historical S50 predictions differ")
                for j,kind in enumerate(SWEEP):
                    rng=generator(stable_seed("S51-A",channel_indices[role],j))
                    if kind=="clean":
                        scores,normed=clean,z0
                    else:
                        changed=torch.cat([intervene(x[i:i+64],kind,edge[role][i:i+64],channel,rng)
                                           for i in range(0,len(y),64)])
                        scores,z=features(model,arm,changed)
                        normed=F.normalize(z)
                    pred=scores.argmax(1)
                    margins=margin(scores,y)
                    drift=(normed-z0).norm(dim=1)
                    if not torch.isfinite(torch.stack((margins,drift))).all():
                        raise ValueError("Nonfinite diagnostic")
                    sep=nearest[y]
                    correct=pred==y
                    before=prediction0==y
                    meta=dict(model=arm,seed=job["seed_label"],site=role,intervention=kind,feature_dim=normed.shape[1])
                    for tx in [None,*range(10)]:
                        mask=torch.ones_like(before) if tx is None else (y==tx)
                        sub=mask & before
                        row=dict(**meta,tx="all" if tx is None else tx+1,n=int(mask.sum()),
                                 correct=int(correct[mask].sum()),accuracy_pct=100*float(correct[mask].float().mean()),
                                 clean_correct=int(sub.sum()),new_errors=int((sub & ~correct).sum()),
                                 recovered=int((mask & ~before & correct).sum()),changed_prediction=int((mask & (pred!=prediction0)).sum()),
                                 mean_margin=float(margins[mask].mean()),margin_change=float((margins-baseline_margin)[mask].mean()),
                                 mean_feature_drift=float(drift[mask].mean()),mean_source_separation=float(sep[mask].mean()),
                                 drift_exceeds_separation_pct=100*float((drift[mask]>sep[mask]).float().mean()),
                                 drift_to_separation=float((drift[mask]/sep[mask]).mean()))
                        if tx is None:
                            all_seeds.append(row)
                        else:
                            details.append(row)
                    columns=[t.cpu().tolist() for t in (y+1,prediction0+1,pred+1,baseline_margin,margins,drift,sep)]
                    writer.writerows((role,kind,i,*values) for i,values in enumerate(zip(*columns)))
        path.with_suffix(".tmp.gz").replace(path)
        print("S51-A complete",job["id"],flush=True)
    write_csv(PUB/"S51_A_PER_SEED.csv",all_seeds)
    write_csv(PUB/"S51_A_PER_TX.csv",details)


if __name__=="__main__":
    diagnose()

