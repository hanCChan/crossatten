"""Evaluate every scene after all 24 author-retained model stages are sealed."""
from execution import *
from active_protocol import active_seal,active_provenance,target_arrays,ACTIVE_SEAL
import numpy as np
from collections import defaultdict

OUT=HERE/"results"


def scores(y,pred):
    matrix=np.bincount(10*y+pred,minlength=100).reshape(10,10)
    support=matrix.sum(1)
    if np.any(support!=200):
        raise ValueError("Target class coverage differs from registration")
    true=np.diag(matrix).astype(float)
    recall=true/support
    denominator=support+matrix.sum(0)
    f1=np.divide(2*true,denominator,out=np.zeros(10),where=denominator>0)
    return dict(accuracy_pct=float(100*recall.mean()),macro_f1_pct=float(100*f1.mean())),matrix,recall


def evaluate():
    plan=active_seal()
    methods=plan["active_methods"]
    OUT.mkdir(parents=True,exist_ok=True)
    provenance=dict(**active_provenance(),checkpoint_seal_sha256=digest(ACTIVE_SEAL))
    target=target_arrays(s["id"] for s in SCENARIOS)
    metrics,recalls,confusion,predictions=[],[],[],[]
    prediction_dir=EXEC/"predictions"
    prediction_dir.mkdir(exist_ok=True)
    for job in plan["jobs"]:
        setup(job["seed"])
        model=build(job["arm"],job["seed"]).cuda()
        model.load_state_dict(torch.load(RUNS/job["id"]/"model.pt",weights_only=True,map_location="cpu"))
        for scenario in SCENARIOS:
            scene=scenario["id"]
            x,y=target[scene]
            logits=predict(model,job["arm"],x).cpu().numpy()
            if logits.shape!=(2000,10) or not np.isfinite(logits).all():
                raise ValueError("Invalid target prediction")
            truth=y.cpu().numpy()
            pred=logits.argmax(1)
            values,matrix,recall=scores(truth,pred)
            base=dict(method=job["arm"],seed=job["seed"],scenario=scene)
            metrics.append(dict(**base,**values))
            for k in range(10):
                recalls.append(dict(**base,physical_tx=k+31,packets=int(matrix[k].sum()),recall_pct=float(100*recall[k])))
                for l in range(10):
                    confusion.append(dict(**base,true_tx=k+31,predicted_tx=l+31,count=int(matrix[k,l])))
            path=prediction_dir/f"{job['id']}__{scene}.npz"
            np.savez_compressed(path,logits=logits,y=truth,pred=pred)
            predictions.append(dict(**base,path=str(path),sha256=digest(path),packet_ledger=PUB/f"S53_{scene}_PACKETS.csv"))
            print("S53 target",job["id"],scene,round(values["accuracy_pct"],3),flush=True)
        del model
        torch.cuda.empty_cache()
    if len(metrics)!=len(plan["jobs"])*len(SCENARIOS):
        raise ValueError("Incomplete method/seed/scene evaluation")
    write_csv(OUT/"S53_SCENE_METRICS.csv",metrics)
    write_csv(OUT/"S53_PER_TX.csv",recalls)
    write_csv(OUT/"S53_CONFUSION.csv",confusion)
    groups=[]
    for method in methods:
        for seed in (5101,5102,5103):
            rows=[r for r in metrics if r["method"]==method and r["seed"]==seed]
            for group,scenes in plan["metric_groups"].items():
                selected=[r for r in rows if r["scenario"] in scenes]
                groups.append(dict(method=method,seed=seed,group=group,scenes=len(selected),
                                   accuracy_pct=float(np.mean([r["accuracy_pct"] for r in selected])),
                                   macro_f1_pct=float(np.mean([r["macro_f1_pct"] for r in selected])),worst_scene=""))
            worst=min(rows,key=lambda r:r["accuracy_pct"])
            groups.append(dict(method=method,seed=seed,group="worst",scenes=1,
                               accuracy_pct=worst["accuracy_pct"],macro_f1_pct=worst["macro_f1_pct"],worst_scene=worst["scenario"]))
    write_csv(OUT/"S53_GROUP_METRICS.csv",groups)
    aggregate=[]
    for method in methods:
        for group in (*plan["metric_groups"],"worst"):
            rows=[r for r in groups if r["method"]==method and r["group"]==group]
            aggregate.append(dict(method=method,group=group,seeds=len(rows),
                **{metric+suffix:float(getattr(np,operation)([r[metric] for r in rows],**options))
                   for metric in ("accuracy_pct","macro_f1_pct")
                   for suffix,operation,options in (("_mean","mean",{}),("_sd","std",dict(ddof=1)))}))
    write_csv(OUT/"S53_SUMMARY.csv",aggregate)
    pairs=[]
    lookup={(r["method"],r["seed"],r["group"]):r for r in groups}
    for other in methods[1:]:
        for seed in (5101,5102,5103):
            for group in (*plan["metric_groups"],"worst"):
                left=lookup[(METHODS[0],seed,group)]
                right=lookup[(other,seed,group)]
                pairs.append(dict(reference=METHODS[0],comparator=other,seed=seed,group=group,
                    accuracy_gain_pp=left["accuracy_pct"]-right["accuracy_pct"],macro_f1_gain_pp=left["macro_f1_pct"]-right["macro_f1_pct"]))
    write_csv(OUT/"S53_PAIRED_GAINS.csv",pairs)
    # Pairing is by registered seed, not an assertion of matching native baseline initialization.
    for item in predictions:
        item["packet_ledger"]=str(item["packet_ledger"])
    write_json(OUT/"S53_EVALUATION_SEAL.json",dict(status="COMPLETE",provenance=provenance,
        predictions=predictions,metrics_sha256={p.name:digest(p) for p in OUT.glob("*.csv")},
        scenes=10,methods=len(methods),seeds=3,physical_receivers=1,
        uncertainty="Seed SD describes optimization variation conditional on these fixed packets and scenes."))


if __name__=="__main__":
    evaluate()
