"""Describe pairwise identity geometry in sealed S50/S51 models, without model selection."""
from collections import defaultdict
import csv
import numpy as np
from balance_common import *
from cohort import ledgers, iq_arrays
from physical import centroids, intervene
from run_experiment import verify_fit

PAIRS=((1,3),(6,7))
TYPES=("clean","cfo_-150","cfo_-25","cfo_25","cfo_150","phase_90","channel")


def selected_source():
    rows=ledgers(SOURCE)
    grouped=defaultdict(list)
    for i,r in enumerate(rows):
        if int(r["tx"]) in (1,3,6,7):
            grouped[r["relative_record"]].append(i)
    ids=[]
    for indices in grouped.values():
        ids.extend(indices[k] for k in np.linspace(0,len(indices)-1,min(3,len(indices)),dtype=int))
    ids.sort()
    write_csv(PUB/"S52_DIAGNOSTIC_SOURCE_PACKETS.csv",
              [dict(source_index=i,**rows[i]) for i in ids])
    return ids,[rows[i] for i in ids]


def attach(model,arm):
    captured={}
    handles=[]
    def retain(name,pre=False):
        def collect(module,inputs,output=None):
            value=inputs[0] if pre else output
            captured[name]=value.detach().float().flatten(1).cpu()
        return collect
    stem=model.net.embedder.cnn_stem
    handles.append(stem.stem.register_forward_hook(retain("Shared_CNN")))
    if arm==ARMS[0]:
        for label,index in enumerate((2,5,8,9),1):
            handles.append(stem.tokenize[index].register_forward_hook(retain(f"HStem_stage{label}")))
    else:
        handles.append(stem.tokenize.register_forward_hook(retain("Long_projection")))
    for index,block in enumerate(model.net.encoder.blocks,1):
        handles.append(block.register_forward_hook(retain(f"MHA{index}")))
    handles.append(model.net.classifier.register_forward_pre_hook(retain("Pooled64",True)))
    return handles,captured


@torch.inference_mode()
def extract(model,arm,x):
    handles,captured=attach(model,arm)
    result=defaultdict(list)
    scores=[]
    try:
        for batch in x.split(16):
            scores.append(model(batch).cpu())
            for name,value in captured.items():
                result[name].append(value)
    finally:
        for h in handles:
            h.remove()
    return torch.cat(scores),{k:F.normalize(torch.cat(v),dim=1) for k,v in result.items()}


def geometries(stage,z,baseline,y,records,meta):
    rows=[]
    for a,b in PAIRS:
        ca,cb=z[y==a].mean(0),z[y==b].mean(0)
        va=(z[y==a]-ca).square().sum(1).mean()
        vb=(z[y==b]-cb).square().sum(1).mean()
        distance=(ca-cb).square().sum()
        mask=(y==a)|(y==b)
        drift=(z[mask]-baseline[mask]).norm(dim=1)
        record_scatter=[]
        for tx,center in ((a,ca),(b,cb)):
            names=sorted({records[i] for i in range(len(y)) if int(y[i])==tx})
            for name in names:
                selected=torch.tensor([t==name and int(y[i])==tx for i,t in enumerate(records)])
                record_scatter.append(float((z[selected].mean(0)-center).square().sum()))
        rows.append(dict(**meta,stage=stage,features=z.shape[1],pair=f"TX{a}_TX{b}",packets=int(mask.sum()),
                         centroid_distance=float(distance.sqrt()),within_class_scatter=float((va+vb)/2),
                         separation_ratio=float(distance/((va+vb)/2).clamp_min(1e-12)),
                         mean_record_centroid_scatter=float(np.mean(record_scatter)),feature_drift=float(drift.mean())))
    return rows


def cfo_source():
    rows=ledgers(("train",))
    output=[]
    grouped=defaultdict(list)
    for r in rows:
        grouped[int(r["tx"]),r["relative_record"]].append(float(r["cfo_hz"]))
    for (tx,record),values in grouped.items():
        output.append(dict(tx=tx,record=record,n=len(values),median_hz=float(np.median(values)),
                           q10_hz=float(np.quantile(values,.1)),q90_hz=float(np.quantile(values,.9))))
    write_csv(PUB/"S52_SOURCE_RECORD_CFO.csv",output)
    rng=np.random.default_rng(52)
    overlaps=[]
    histograms=[]
    by_tx={t:np.array([float(r["cfo_hz"]) for r in rows if int(r["tx"])==t]) for t in (1,3,6,7)}
    for a,b in PAIRS:
        centers=[np.median(by_tx[t]) for t in (a,b)]
        delta=abs(centers[0]-centers[1])
        for kind in ("raw","uniform_150"):
            values=[v if kind=="raw" else (v[:,None]+rng.uniform(-150,150,(len(v),64))).ravel()
                    for v in (by_tx[a],by_tx[b])]
            edges=np.linspace(min(v.min() for v in values)-1,max(v.max() for v in values)+1,101)
            density=[np.histogram(v,bins=edges)[0]/len(v) for v in values]
            overlaps.append(dict(pair=f"TX{a}_TX{b}",condition=kind,raw_median_distance_hz=delta,
                                 median_center_uniform_interval_overlap=max(0.,300-delta)/300,
                                 histogram_overlap_coefficient=float(np.minimum(*density).sum()),
                                 histogram_bins=100,monte_carlo_draws_per_packet=1 if kind=="raw" else 64))
            histograms.extend(dict(pair=f"TX{a}_TX{b}",condition=kind,bin_left_hz=edges[k],bin_right_hz=edges[k+1],
                                   tx_a_mass=density[0][k],tx_b_mass=density[1][k]) for k in range(100))
    write_csv(PUB/"S52_CFO_OVERLAP.csv",overlaps)
    write_csv(PUB/"S52_CFO_HISTOGRAMS.csv",histograms)


@torch.inference_mode()
def run():
    PUB.mkdir(parents=True,exist_ok=True)
    setup(5252)
    torch.backends.cudnn.allow_tf32=False
    write_json(PUB/"S52_DIAGNOSTIC_PROTOCOL.json",dict(torch=str(torch.__version__),
        source="deterministic maximum three evenly spaced packets per raw source record, TX1/3/6/7",
        cfo_distribution="4000 original S50 training packets only",
        stage_features="entire native tensor flattened and per-packet unit normalized",
        stages="shared CNN; four HStem stages or one FR/LP projection; MHA1/2; pooled64",
        precision="FP32; TF32 disabled",selection_dependency=False,
        intervals=list(TYPES),code_sha256=sha(Path(__file__))))
    spec=verify_registration()
    ids,source_rows=selected_source()
    sx,sy=iq_arrays(SOURCE)
    sx,sy=sx[ids],sy[ids]+1
    office,oy=iq_arrays(("location3",))
    office_ids=[i for i,y in enumerate(oy.tolist()) if y+1 in (1,3,6,7)]
    office,oy=office[office_ids],oy[office_ids]+1
    all_office_rows=ledgers(("location3",))
    office_rows=[all_office_rows[i] for i in office_ids]
    channel=Channel("cuda")
    geometry,margin_rows,complements=[],[],[]
    old_seal=read_json(BASE/"runs/S50_CHECKPOINT_SEAL.json")
    new_seal=read_json(PREVIOUS/"final/S51_C_CHECKPOINT_SEAL.json")
    score_cache={}
    for version,root,seal in (("S50",BASE/"runs",old_seal),("S51_A2",PREVIOUS/"final",new_seal)):
        for item in seal["fits"]:
            job=item["job"]
            if job["arm"]==MA:
                continue
            verify_fit(root/job["id"],job,seal["provenance"])
            model=build(job["arm"],job["seed"]).cuda().eval()
            model.load_state_dict(torch.load(root/job["id"]/"model.pt",weights_only=True,map_location="cpu"))
            clean_scores,clean_features=extract(model,job["arm"],sx)
            for kind in TYPES:
                x=sx if kind=="clean" else intervene(sx,kind,None,channel,generator(5200+TYPES.index(kind)))
                scores,layers=(clean_scores,clean_features) if kind=="clean" else extract(model,job["arm"],x)
                meta=dict(version=version,model=job["arm"],seed=job["seed_label"],population="source",condition=kind)
                labels=sy.cpu()
                for name,z in layers.items():
                    geometry.extend(geometries(name,z,clean_features[name],labels,
                                    [r["relative_record"] for r in source_rows],meta))
                for k,(row,label) in enumerate(zip(source_rows,labels.tolist(),strict=True)):
                    other={1:3,3:1,6:7,7:6}[label]
                    excluded=scores[k].clone()
                    excluded[label-1]=-torch.inf
                    margin_rows.append(dict(**meta,iq_sha256=row["iq_sha256"],tx=label,record=row["relative_record"],
                        pair_margin=float(scores[k,label-1]-scores[k,other-1]),
                        true_margin=float(scores[k,label-1]-excluded.max()),pred_tx=int(scores[k].argmax())+1))
                del layers
            del clean_features
            scores,layers=extract(model,job["arm"],office)
            meta=dict(version=version,model=job["arm"],seed=job["seed_label"],population="office",condition="clean")
            for name,z in layers.items():
                geometry.extend(geometries(name,z,z,oy.cpu(),[r["relative_record"] for r in office_rows],meta))
            for k,(row,label) in enumerate(zip(office_rows,oy.cpu().tolist(),strict=True)):
                other={1:3,3:1,6:7,7:6}[label]
                excluded=scores[k].clone()
                excluded[label-1]=-torch.inf
                margin_rows.append(dict(**meta,iq_sha256=row["iq_sha256"],tx=label,record=row["relative_record"],
                    pair_margin=float(scores[k,label-1]-scores[k,other-1]),
                    true_margin=float(scores[k,label-1]-excluded.max()),pred_tx=int(scores[k].argmax())+1))
            pred=scores.argmax(1)+1
            key=job["arm"],job["seed_label"]
            if version=="S50":
                score_cache[key]=pred
            else:
                before=score_cache[key]
                for label in (1,3,6,7):
                    mask=oy.cpu()==label
                    true=oy.cpu()
                    complements.append(dict(model=job["arm"],seed=job["seed_label"],tx=label,packets=int(mask.sum()),
                        both_correct=int((mask&(before==true)&(pred==true)).sum()),
                        only_original_correct=int((mask&(before==true)&(pred!=true)).sum()),
                        only_a2_correct=int((mask&(before!=true)&(pred==true)).sum()),
                        both_wrong=int((mask&(before!=true)&(pred!=true)).sum()),
                        status="label-assisted descriptive diagnostic"))
            del model,layers
            print("Stage diagnosis",version,job["id"],flush=True)
    write_csv(PUB/"S52_STAGE_GEOMETRY.csv",geometry)
    write_csv(PUB/"S52_PAIR_MARGINS.csv",margin_rows)
    write_csv(PUB/"S52_OFFICE_COMPLEMENTARITY.csv",complements)
    cfo_source()


if __name__=="__main__":
    run()
