"""Reconstruct the S52 source decision and uniform evaluation from record/packet counts."""
import math
import numpy as np
import pandas as pd
from balance_common import *
from run_final import final_context
from evaluate_selected import RESULTS


def require(ok,message):
    if not ok:
        raise ValueError(message)


def source_check():
    spec=verify_registration()
    held=pd.read_csv(PUB/"S52_HELD_RECORDS.csv")
    folds=pd.read_csv(PUB/"S52_SOURCE_FOLDS.csv")
    require(len(folds)==6 and not folds.duplicated(["strategy","fold"]).any(),"Incomplete source table")
    indices=pd.read_csv(PREVIOUS_PUB/"S51_SOURCE_FOLDS.csv")
    for row in folds.itertuples():
        values=held[(held.strategy==row.strategy)&(held.fold==row.fold)]
        clean=values[values.intervention=="clean"]
        expected=indices[(indices.fold==row.fold)&(indices.role=="validation")].record.value_counts()
        require(all(expected[r.record]==r.n for r in values.itertuples()),"Record coverage changed")
        ratios=100*clean.correct/clean.n
        require(np.allclose((ratios.min(),ratios.quantile(.1)),(row.worst_record_pct,row.q10_record_pct),atol=1e-10),"Tail metric mismatch")
        by_tx=values.merge(indices[(indices.fold==row.fold)&(indices.role=="validation")][["record","tx"]].drop_duplicates(),on="record",validate="many_to_one")
        g=by_tx.groupby(["intervention","tx"])[["n","correct"]].sum()
        acc=(100*g.correct/g.n).groupby(level="intervention").mean()
        require(np.allclose((acc["clean"],acc.drop("clean").mean()),(row.clean_pct,row.stress_pct),atol=1e-5),"Source accuracy mismatch")
    data={(r.strategy,r.fold):r for r in folds.itertuples()}
    eligible=[]
    for strategy in ("A3","A4"):
        valid=True
        for fold in (0,1):
            a,b=data[strategy,fold],data["A2",fold]
            valid=valid and a.clean_pct>=b.clean_pct-1 and a.stress_pct>=b.stress_pct-1 and a.worst_record_pct>=b.worst_record_pct+1 and a.q10_record_pct>=b.q10_record_pct
        if valid:
            eligible.append(strategy)
    def rank(strategy):
        a,b=data[strategy,0],data[strategy,1]
        return min(a.q10_record_pct,b.q10_record_pct),(a.worst_record_pct+b.worst_record_pct)/2,strategy=="A4",(a.stress_pct+b.stress_pct)/2
    chosen=max(eligible,key=rank) if eligible else "A2"
    decision=read_json(PUB/"S52_DECISION.json")
    require(decision["selected"]==chosen and decision["eligible"]==eligible,"Frozen decision rule mismatch")
    updates=0
    for fold in (0,1):
        folder=OUT/"screen"/f"A4_fold{fold}"
        result=read_json(folder/"result.json")
        verify_fit(folder,result["job"],result["provenance"])
        history=pd.read_csv(folder/"history.csv")
        require(len(history)==80 and result["selected_epoch"]==int(history.source_validation_ce.idxmin()+1),"A4 selection mismatch")
        updates+=result["updates"]
    require(updates==5600,"Unexpected A4 screening budget")
    return dict(new_screen_fits=2,screen_epochs=160,screen_updates=updates,screen_forward_views=704000,
                selected=chosen,eligible=eligible,source_fold_cells=6)


def final_check():
    root,jobs,fits,binding=final_context()
    predictions=pd.read_csv(RESULTS/"S52_PREDICTIONS.csv")
    metrics=pd.read_csv(RESULTS/"S52_SITE_PER_SEED.csv")
    recalls=pd.read_csv(RESULTS/"S52_TX_PER_SEED.csv")
    matrices=read_json(RESULTS/"S52_CONFUSIONS.json")
    require(len(predictions)==10800 and len(metrics)==27 and len(recalls)==270,"Incomplete final populations")
    require(not predictions.duplicated(["model","seed","location","packet_index"]).any(),"Repeated predictions")
    require(predictions.correct.eq(predictions.tx.eq(predictions.pred_tx).astype(int)).all(),"Correctness mismatch")
    for (arm,seed,site),g in predictions.groupby(["model","seed","location"]):
        cm=np.zeros((10,10),dtype=np.int64)
        np.add.at(cm,(g.tx.to_numpy()-1,g.pred_tx.to_numpy()-1),1)
        require(np.array_equal(cm,matrices[f"{arm}__{seed}__{site}"]) and np.array_equal(cm.sum(1),np.full(10,40)),"Confusion/count mismatch")
        accuracy=100*cm.diagonal().sum()/cm.sum()
        macro=100*(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()
        row=metrics[(metrics.model==arm)&(metrics.seed==seed)&(metrics.location==site)].iloc[0]
        require(np.allclose((row.accuracy_pct,row.macro_f1_pct),(accuracy,macro),atol=1e-5),"Final metrics mismatch")
    if binding["strategy"]=="A2":
        require(binding["new_fits"]==0 and predictions.pred_tx.eq(predictions.a2_pred_tx).all(),"A2 reuse differed")
    for seed in (5101,5102,5103):
        data=pd.read_csv(OUT/f"HStem-MHA__{seed}_cfo.csv.gz")
        require(len(data)==14400 and not data.duplicated(["site","hz","packet_index"]).any(),"CFO packet coverage")
        data["correct"]=data.tx.eq(data.prediction).astype(int)
        data["changed_prediction"]=data.clean_prediction.ne(data.prediction).astype(int)
        table=pd.read_csv(RESULTS/"S52_CFO_STATISTICS.csv")
        table=table[(table.seed==seed)&(table.tx.astype(str)=="all")].set_index(["site","hz"]).sort_index()
        counts=data.groupby(["site","hz"])[["correct","changed_prediction"]].sum()
        require(np.array_equal(table[["correct","changed_prediction"]],counts),"CFO statistics mismatch")
    costs=pd.read_csv(RESULTS/"S52_INFERENCE.csv")
    require(set(zip(costs.model,costs.batch))=={(a,b) for a in ARMS for b in (1,128)},"Inference grid incomplete")
    return dict(new_final_fits=binding["new_fits"],new_final_updates=binding["new_updates"],
                sealed_reference_or_new_fits=9,target_predictions=10800,confusions=27,tx_recalls=270,
                cfo_decisions=43200,inference_rows=8)


def view_check():
    from physical import awgn
    x=torch.randn((4,2,8192),device="cuda",generator=generator(5234))
    channel=Channel("cuda")
    sampled=views(x,"A4",channel,[generator(600+k) for k in range(4)])
    weak=awgn(x,0,50,generator(603))
    reference=physical.augmented_views(x,"A2",150,channel,[generator(600+k) for k in range(3)])
    require(torch.equal(sampled[:len(x)],weak),"Weak view includes extra interventions")
    require(torch.equal(sampled[len(x):],reference[len(x):]),"Strong view differs from exact A2")
    return dict(weak_view_bit_exact_to_original_awgn=True,strong_view_bit_exact_to_a2_second_view=True)


if __name__=="__main__":
    report=dict(source=source_check(),final=final_check(),view_adapter=view_check())
    write_json(PUB/"S52_VERIFICATION.json",report)
    print("S52 verification complete",report,flush=True)
