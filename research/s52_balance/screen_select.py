"""Add only two A4 fits, then select from frozen source records."""
import math
from statistics import mean
import numpy as np
import pandas as pd
from balance_common import *
from cohort import iq_arrays, context, read_csv
from balance_training import fit, entry_check


def record_summary(strategy,fold,rows):
    clean=[r for r in rows if r["intervention"]=="clean"]
    stress={r["intervention"]:float(r["tx_balanced_accuracy_pct"]) for r in rows if r["intervention"]!="clean"}
    record=[100*int(r["correct"])/int(r["n"]) for r in clean]
    return dict(strategy=strategy,fold=fold,clean_pct=float(clean[0]["tx_balanced_accuracy_pct"]),
                stress_pct=mean(stress.values()),worst_record_pct=min(record),
                q10_record_pct=float(np.quantile(record,.1)),records=len(record))


@torch.inference_mode()
def margins(folder,seed,strategy,fold,x,y):
    model=build(ARMS[0],seed).cuda().eval()
    model.load_state_dict(torch.load(folder/"model.pt",weights_only=True,map_location="cpu"))
    logits=predict(model,ARMS[0],x)
    correct=logits.gather(1,y[:,None]).flatten()
    other=logits.masked_fill(F.one_hot(y,10).bool(),-torch.inf).amax(1)
    difference=correct-other
    return [dict(strategy=strategy,fold=fold,tx=k+1,packets=int((y==k).sum()),
                 mean_true_class_margin=float(difference[y==k].mean()),
                 q10_true_class_margin=float(torch.quantile(difference[y==k],.1))) for k in range(10)]


def run():
    spec=freeze()
    entry_check()
    with exclusive(OUT/"screen"):
        x,y=iq_arrays(SOURCE)
        edge=context(SOURCE)
        table=read_csv(PREVIOUS_PUB/"S51_SOURCE_FOLDS.csv")
        summaries,all_margins,held=[],[],[]
        for fold in (0,1):
            rows=[r for r in table if int(r["fold"])==fold]
            train_ids=[int(r["source_index"]) for r in rows if r["role"]=="train"]
            validation=[r for r in rows if r["role"]=="validation"]
            ids=[int(r["source_index"]) for r in validation]
            vx,vy=x[ids],y[ids]
            seed=stable_seed("S51-B-paired",5101,fold)
            arm="A4"
            initial=build(ARMS[0],seed)
            steps=math.ceil(len(train_ids)/64)
            job=dict(id=f"A4_fold{fold}",arm=ARMS[0],seed=seed,seed_label=5101,fold=fold,
                     train_packets=len(train_ids),validation_packets=len(ids),batch_unique_packets=64,
                     epoch_limit=80,updates_per_epoch=steps,update_limit=80*steps,parameters=133690,
                     shared_initial_sha256=shared_hash(initial))
            del initial
            folder=OUT/"screen"/job["id"]
            provenance=dict(registration_sha256=sha(PUB/"S52_REGISTRATION.json"))
            fit(folder,job,arm,dict(train=(x[train_ids],y[train_ids]),validation=(vx,vy)),provenance,balanced=True)
            # Reuse the exact existing pressure-test function and random realizations.
            wrapper=dict(config=dict(strategy=arm,fold=fold,seed=seed))
            current=previous_screen.score(folder,wrapper,vx,vy,edge[ids],[r["record"] for r in validation])
            for strategy in ("A2","A3","A4"):
                source_folder=folder if strategy=="A4" else PREVIOUS/"screen"/f"{strategy}_fold{fold}"
                values=current if strategy=="A4" else read_csv(source_folder/"held_records.csv")
                summaries.append(record_summary(strategy,fold,values))
                all_margins.extend(margins(source_folder,seed,strategy,fold,vx,vy))
                held.extend(values)
            print("S52 fold complete",fold,flush=True)
        write_csv(PUB/"S52_SOURCE_FOLDS.csv",summaries)
        write_csv(PUB/"S52_SOURCE_TX_MARGINS.csv",all_margins)
        write_csv(PUB/"S52_HELD_RECORDS.csv",held)
        lookup={(r["strategy"],r["fold"]):r for r in summaries}
        eligible=[]
        checks={}
        for strategy in ("A3","A4"):
            checks[strategy]=[]
            for fold in (0,1):
                a,b=lookup[strategy,fold],lookup["A2",fold]
                ok=(a["clean_pct"]>=b["clean_pct"]-1 and a["stress_pct"]>=b["stress_pct"]-1
                    and a["worst_record_pct"]>=b["worst_record_pct"]+1 and a["q10_record_pct"]>=b["q10_record_pct"])
                checks[strategy].append(ok)
            if all(checks[strategy]):
                eligible.append(strategy)
        def rank(strategy):
            values=[lookup[strategy,f] for f in (0,1)]
            return (min(v["q10_record_pct"] for v in values),mean(v["worst_record_pct"] for v in values),
                    strategy=="A4",mean(v["stress_pct"] for v in values))
        chosen=max(eligible,key=rank) if eligible else "A2"
        write_json(PUB/"S52_DECISION.json",dict(registration_sha256=sha(PUB/"S52_REGISTRATION.json"),
                  eligible=eligible,per_fold_eligible=checks,selected=chosen,values=summaries,
                  source_only=True,final_jobs=spec["final"]["jobs"]))
        print("S52 SOURCE DECISION",chosen,flush=True)


if __name__=="__main__":
    run()
