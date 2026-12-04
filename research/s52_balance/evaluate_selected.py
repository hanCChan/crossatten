"""Uniform S52 evaluation after all nine selected weights are sealed."""
import csv
import gzip
from collections import defaultdict
import pandas as pd
from balance_common import *
from run_final import final_context
from run_experiment import benchmark, metrics
from diagnose import features, margin
from cohort import ledgers

CFO=(-200,-100,-50,-25,25,50,100,200)
RESULTS=PUB/"final"


def reference_packets():
    result={}
    for version,path in (("S50",ROOT/"research/s50_osu_ma/results/S50_DIAGNOSTIC_PREDICTIONS.csv"),
                         ("S51_A2",PREVIOUS_PUB/"final/S51_C_PREDICTIONS.csv")):
        table=pd.read_csv(path)
        for (arm,seed,site),g in table.groupby(["model","seed","location"],sort=False):
            result[version,arm,int(seed),site]={r.iq_sha256:(int(r.tx),int(r.pred_tx)) for r in g.itertuples()}
    return result


@torch.inference_mode()
def evaluate():
    root,jobs,fits,binding=final_context()
    RESULTS.mkdir(parents=True,exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    target=load_arrays(BASE/"target",SITES,verified_arrays())
    led={s:ledgers((s,)) for s in SITES}
    before=reference_packets()
    records,site_rows,tx_rows,costs=[],[],[],[]
    confusions={}
    for job in jobs:
        arm,seed=job["arm"],job["seed_label"]
        model=build(arm,job["seed"]).cuda().eval()
        model.load_state_dict(torch.load(root/job["id"]/"model.pt",weights_only=True,map_location="cpu"))
        for site in SITES:
            x,y=target[site]
            logits=predict(model,arm,x)
            values,matrix=metrics(logits,y)
            identity=dict(model=arm,seed=seed,location=site,strategy=binding["strategy"])
            site_rows.append(dict(**identity,**values))
            confusions[f"{job['id']}__{site}"]=matrix
            for tx,(actual,guess,row) in enumerate(zip(y.tolist(),logits.argmax(1).tolist(),led[site],strict=True)):
                old=before["S50",arm,seed,site][row["iq_sha256"]]
                a2=before["S51_A2",arm,seed,site][row["iq_sha256"]]
                if old[0]!=actual+1 or a2[0]!=actual+1 or int(row["tx"])!=actual+1:
                    raise ValueError("Packet label mismatch")
                records.append(dict(**identity,packet_index=tx,iq_sha256=row["iq_sha256"],tx=actual+1,pred_tx=guess+1,
                                    correct=int(actual==guess),s50_pred_tx=old[1],a2_pred_tx=a2[1]))
            for tx,row in enumerate(matrix,1):
                tx_rows.append(dict(**identity,tx=tx,packets=sum(row),correct=row[tx-1],
                                    accuracy_pct=100*row[tx-1]/sum(row)))
        del model
        print("S52 unified evaluation",job["id"],flush=True)
    del target,x,y,logits
    torch.cuda.empty_cache()
    for arm in ARMS:
        if arm==MA:
            job=next(j for j in read_json(BUNDLE/"S50_REGISTRATION.json")["jobs"] if j["arm"]==MA)
            folder=BASE/"runs"
        else:
            job=next(j for j in jobs if j["arm"]==arm)
            folder=root
        model=build(arm,job["seed"]).cuda().eval()
        model.load_state_dict(torch.load(folder/job["id"]/"model.pt",weights_only=True,map_location="cpu"))
        costs.extend(benchmark(model,arm))
        del model
        torch.cuda.empty_cache()
    write_csv(RESULTS/"S52_SITE_PER_SEED.csv",site_rows)
    write_csv(RESULTS/"S52_TX_PER_SEED.csv",tx_rows)
    write_csv(RESULTS/"S52_PREDICTIONS.csv",records)
    write_json(RESULTS/"S52_CONFUSIONS.json",confusions)
    write_csv(RESULTS/"S52_INFERENCE.csv",costs)


@torch.inference_mode()
def cfo_evaluate():
    root,jobs,_,binding=final_context()
    target=load_arrays(BASE/"target",SITES,verified_arrays())
    source=load_arrays(BASE/"source",SOURCE,verified_arrays())
    populations=dict(validation=source["validation"],**target)
    channel=Channel("cuda")
    rows=[]
    for job in jobs:
        if job["arm"]!=ARMS[0]:
            continue
        model=build(job["arm"],job["seed"]).cuda().eval()
        model.load_state_dict(torch.load(root/job["id"]/"model.pt",weights_only=True,map_location="cpu"))
        _,z=features(model,job["arm"],source["train"][0])
        from physical import centroids
        center=centroids(F.normalize(z),source["train"][1])
        distance=torch.cdist(center,center)
        distance.fill_diagonal_(torch.inf)
        nearest=distance.min(1).values
        path=OUT/(job["id"]+"_cfo.csv.gz")
        with gzip.open(path.with_suffix(".tmp.gz"),"wt",encoding="utf-8",newline="") as stream:
            writer=csv.writer(stream,lineterminator="\n")
            writer.writerow(("site","hz","packet_index","tx","clean_prediction","prediction","clean_margin","margin",
                             "feature_drift","source_separation"))
            for site,(x,y) in populations.items():
                clean,z0=features(model,job["arm"],x)
                norm=F.normalize(z0)
                m0=margin(clean,y)
                pred0=clean.argmax(1)
                for hz in (0,*CFO):
                    logits,z=(clean,norm) if hz==0 else features(model,job["arm"],physical.rotate(x,hz,0))
                    z=norm if hz==0 else F.normalize(z)
                    pred=logits.argmax(1)
                    margins=margin(logits,y)
                    drift=(z-norm).norm(dim=1)
                    separation=nearest[y]
                    for tx in (None,*range(10)):
                        mask=torch.ones_like(y,dtype=torch.bool) if tx is None else y==tx
                        common=mask&(pred0==y)
                        rows.append(dict(model=job["arm"],seed=job["seed_label"],strategy=binding["strategy"],
                            site=site,hz=hz,tx="all" if tx is None else tx+1,n=int(mask.sum()),
                            correct=int((mask&(pred==y)).sum()),clean_correct=int(common.sum()),
                            new_errors=int((common&(pred!=y)).sum()),
                            recovered=int((mask&(pred0!=y)&(pred==y)).sum()),
                            changed_prediction=int((mask&(pred!=pred0)).sum()),
                            accuracy_pct=100*float((pred[mask]==y[mask]).float().mean()),
                            mean_margin=float(margins[mask].mean()),margin_change=float((margins-m0)[mask].mean()),
                            mean_feature_drift=float(drift[mask].mean()),mean_source_separation=float(separation[mask].mean()),
                            drift_to_separation=float((drift[mask]/separation[mask]).mean())))
                    columns=[v.cpu().tolist() for v in (y+1,pred0+1,pred+1,m0,margins,drift,separation)]
                    writer.writerows((site,hz,i,*values) for i,values in enumerate(zip(*columns)))
        path.with_suffix(".tmp.gz").replace(path)
        del model
        print("S52 CFO",job["id"],flush=True)
    write_csv(RESULTS/"S52_CFO_STATISTICS.csv",rows)


def summarize():
    current=pd.read_csv(RESULTS/"S52_SITE_PER_SEED.csv")
    old=pd.read_csv(ROOT/"research/s50_osu_ma/results/S50_SITE_PER_SEED.csv")
    a2=pd.read_csv(PREVIOUS_PUB/"final/S51_C_SITE_PER_SEED.csv")
    tables=pd.concat([old.assign(version="S50"),a2.assign(version="S51_A2"),
                      current.assign(version="S52_"+current.strategy)],ignore_index=True)
    seed=tables.groupby(["version","model","seed"],sort=False)[["accuracy_pct","macro_f1_pct"]].mean().reset_index()
    seed.to_csv(RESULTS/"S52_EQUAL_SITE_PER_SEED.csv",index=False,lineterminator="\n")
    summary=seed.groupby(["version","model"],sort=False)[["accuracy_pct","macro_f1_pct"]].agg(["mean","std"])
    summary.columns=["_".join(c) for c in summary.columns]
    summary.reset_index().to_csv(RESULTS/"S52_SUMMARY.csv",index=False,lineterminator="\n")
    site=tables.groupby(["version","model","location"],sort=False)[["accuracy_pct","macro_f1_pct"]].mean().reset_index()
    site.to_csv(RESULTS/"S52_SITE_SUMMARY.csv",index=False,lineterminator="\n")
    predictions=pd.read_csv(RESULTS/"S52_PREDICTIONS.csv")
    flips=[]
    for (model,label,place),g in predictions.groupby(["model","seed","location"]):
        for tx in (None,*range(1,11)):
            sub=g if tx is None else g[g.tx==tx]
            for version,column in (("S50","s50_pred_tx"),("S51_A2","a2_pred_tx")):
                before=sub[column].eq(sub.tx)
                after=sub.pred_tx.eq(sub.tx)
                flips.append(dict(model=model,seed=label,location=place,tx="all" if tx is None else tx,
                    reference=version,n=len(sub),before_correct=int(before.sum()),after_correct=int(after.sum()),
                    recovered=int((~before&after).sum()),lost=int((before&~after).sum())))
    write_csv(RESULTS/"S52_ERROR_FLIPS.csv",flips)
    refs=[pd.read_csv(PREVIOUS_PUB/"final/S51_C_CFO_COMPARISON.csv")]
    new=pd.read_csv(RESULTS/"S52_CFO_STATISTICS.csv")
    new=new[new.tx.astype(str)=="all"].copy()
    new["flip_pct"]=100*new.changed_prediction/new.n
    new["correct_to_error_pct"]=100*new.new_errors/new.clean_correct
    new["version"]="S52_"+new.strategy
    pooled=new.groupby(["version","site","hz"]).mean(numeric_only=True).reset_index()
    pd.concat([refs[0],pooled],ignore_index=True).to_csv(RESULTS/"S52_CFO_COMPARISON.csv",index=False,lineterminator="\n")
    pairs=[]
    latest=seed[seed.version.str.startswith("S52_")].set_index(["model","seed"])
    for version in seed.version.unique():
        for arm in ARMS:
            g=seed[(seed.version==version)&(seed.model==arm)]
            if g.empty:
                continue
            for row in g.itertuples():
                h=latest.loc[ARMS[0],row.seed]
                pairs.append(dict(reference_version=version,reference_model=arm,seed=row.seed,
                                  hstem_accuracy_difference_pp=h.accuracy_pct-row.accuracy_pct,
                                  hstem_f1_difference_pp=h.macro_f1_pct-row.macro_f1_pct))
    write_csv(RESULTS/"S52_PAIRED_GAINS.csv",pairs)


if __name__=="__main__":
    evaluate()
    cfo_evaluate()
    summarize()
