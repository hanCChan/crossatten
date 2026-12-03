"""Independently reconstruct S51-A/B tables from packet decisions and record counts."""
import csv
import gzip
import math
from collections import Counter
from statistics import mean
import numpy as np
import pandas as pd
from physical import ARMS, MA, SWEEP, STRESS, HERE
from cohort import BASE, BUNDLE, OUT, PUB, SOURCE, SITES, ledgers, sealed_jobs
from run_experiment import read_json, write_csv, write_json, sha

PAIRS={1:3,2:4,7:6,9:10}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def verify_a():
    metrics=pd.read_csv(PUB/"S51_A_PER_SEED.csv")
    txs=pd.read_csv(PUB/"S51_A_PER_TX.csv")
    frozen=pd.read_csv(HERE.parent/"s50_osu_ma/results/S50_DIAGNOSTIC_PREDICTIONS.csv")
    hist={r:ledgers((r,)) for r in ("validation",*SITES)}
    pairs=[]
    expected=12*4*len(SWEEP)
    need(len(metrics)==expected and len(txs)==10*expected,"S51-A row counts")
    packets=0
    for job in sealed_jobs():
        arm,seed=job["arm"],job["seed_label"]
        path=OUT/(job["id"]+"_interventions.csv.gz")
        data=pd.read_csv(path)
        identity=["site","intervention","packet_index"]
        need(len(data)==4*400*len(SWEEP) and not data.duplicated(identity).any(),"Repeated packet/intervention")
        for site,labels in hist.items():
            clean=data[(data.site==site)&(data.intervention=="clean")].sort_values("packet_index")
            need(len(clean)==400 and np.array_equal(clean.tx,[int(r["tx"]) for r in labels]),"Packet labels")
            if site in SITES:
                known=frozen[(frozen.model==arm)&(frozen.seed==seed)&(frozen.location==site)]
                need(np.array_equal(known.pred_tx,clean.prediction) and np.array_equal(known.iq_sha256,[r["iq_sha256"] for r in labels]),"S50 individual predictions mismatch")
        data["correct"]=(data.tx==data.prediction).astype(int)
        data["clean_correct"]=(data.tx==data.clean_prediction).astype(int)
        data["new_errors"]=(data.clean_correct.astype(bool)&~data.correct.astype(bool)).astype(int)
        data["recovered"]=(~data.clean_correct.astype(bool)&data.correct.astype(bool)).astype(int)
        data["changed_prediction"]=(data.prediction!=data.clean_prediction).astype(int)
        data["margin_change"]=data.margin-data.clean_margin
        data["drift_to_separation"]=data.feature_drift/data.source_separation
        data["drift_exceeds_separation_pct"]=100*(data.feature_drift>data.source_separation)
        for ks,table in ((["site","intervention"],metrics),(["site","intervention","tx"],txs)):
            counts=["correct","clean_correct","new_errors","recovered","changed_prediction"]
            cols=["margin_change","drift_to_separation","drift_exceeds_separation_pct"]
            g=data.groupby(ks,sort=True)
            ref=table[(table.model==arm)&(table.seed==seed)].set_index(ks).sort_index()
            need(list(ref.index)==list(g.size().index),"Metric keys")
            need(np.array_equal(ref[counts],g[counts].sum()),"Decision counts")
            need(np.allclose(ref[cols],g[cols].mean(),atol=3e-5),"Feature or margin reconstruction")
            need(np.allclose(ref.accuracy_pct,100*g.correct.mean(),atol=1e-5),"Accuracy reconstruction")
        for tx,confused in PAIRS.items():
            subset=data[data.tx==tx].assign(to_confuser=lambda t:t.prediction==confused,
                    before_confuser=lambda t:t.clean_prediction==confused)
            for (site,kind),g in subset.groupby(["site","intervention"]):
                pairs.append(dict(model=arm,seed=seed,site=site,intervention=kind,tx=tx,confuser=confused,n=len(g),
                                  clean_to_confuser=int(g.before_confuser.sum()),to_confuser=int(g.to_confuser.sum()),
                                  recovered_from_confuser=int((g.before_confuser & (g.correct==1)).sum()),
                                  correct=int(g.correct.sum()),mean_margin=float(g.margin.mean())))
        packets+=len(data)
    write_csv(PUB/"S51_FOCUS_ERRORS.csv",pairs)
    return dict(weights=12,interventions=len(SWEEP),frozen_target_predictions_matched=len(frozen),
                packet_intervention_decisions=packets,site_seed_cells=expected,per_tx_cells=len(txs))


def verify_b():
    ledger=pd.read_csv(PUB/"S51_SOURCE_FOLDS.csv")
    reg=read_json(PUB/"S51_B_REGISTRATION.json")
    need(sha(PUB/"S51_SOURCE_FOLDS.csv")==reg["ledger_sha256"],"Source ledger hash")
    for name,digest in reg["code_sha256"].items():
        need(sha(HERE/name)==digest,"Frozen source code changed")
    summary=pd.read_csv(PUB/"S51_B_FOLDS.csv")
    need(len(summary)==8 and len(summary[["strategy","fold"]].drop_duplicates())==8,"Incomplete screening")
    sums=0
    recs=[]
    for fold,table in ledger.groupby("fold"):
        val=table[table.role=="validation"]
        fit=table[table.role=="train"]
        need(not set(val.date)&set(fit.date) and not set(val.raw_sha256)&set(fit.raw_sha256),"Date/record leakage")
        need(len(set(val.tx))==len(set(fit.tx))==10,"Missing TX")
        for arm in reg["fit"]["strategies"]:
            folder=OUT/"screen"/f"{arm}_fold{fold}"
            seal=read_json(folder/"seal.json")
            for name,digest in seal["hashes"].items():
                need(sha(folder/name)==digest,"Seal hash mismatch")
            history=pd.read_csv(folder/"history.csv")
            chosen=int(history.source_clean_ce.idxmin()+1)
            need(len(history)==80 and seal["best_epoch"]==chosen,"Checkpoint selection")
            need(seal["updates"]==80*math.ceil(len(fit)/64) and seal["forward_views"]==160*len(fit),"Budget mismatch")
            sums+=seal["updates"]
            rows=pd.read_csv(folder/"held_records.csv").merge(val[["record","tx"]].drop_duplicates(),on="record",validate="many_to_one")
            ratios=rows.groupby(["intervention","tx"])[["n","correct"]].sum()
            by_stress=(100*ratios.correct/ratios.n).groupby(level="intervention").mean()
            need(set(by_stress.index)=={"clean",*STRESS},"Stress coverage")
            record_n=val.record.value_counts().to_dict()
            need(all(t.n==record_n[t.record] for t in rows.itertuples()),"Record packet counts")
            need(rows.groupby("intervention").n.sum().eq(len(val)).all(),"Stress denominators")
            clean=rows[rows.intervention=="clean"]
            dest=summary[(summary.strategy==arm)&(summary.fold==fold)].iloc[0]
            need(np.allclose([dest.clean_pct,dest.worst_record_pct,dest.stress_pct],
                             [by_stress.clean,min(100*clean.correct/clean.n),by_stress[list(STRESS)].mean()],atol=1e-5),"Reconstructed selection metrics")
            recs.append(rows)
    held=pd.concat(recs,ignore_index=True)
    held.to_csv(PUB/"S51_B_HELD_RECORDS.csv",index=False,lineterminator="\n")
    means=summary.groupby("strategy").mean(numeric_only=True)
    base=means.loc["A0"]
    eligible=[a for a in ("A1","A2","A3") if means.loc[a,"clean_pct"]>=base.clean_pct-1
              and means.loc[a,"stress_pct"]>=base.stress_pct+1 and means.loc[a,"worst_record_pct"]>=base.worst_record_pct]
    selected=next((a for a in eligible if means.loc[a,"stress_pct"]>=means.loc[eligible,"stress_pct"].max()-1),"A0")
    decision=read_json(PUB/"S51_B_DECISION.json")
    need(eligible==decision["eligible"] and selected==decision["selected"],"Selection rule")
    return dict(fits=8,epochs=640,actual_updates=sums,source_packets=4400,views=4400*160*4,
                held_record_rows=len(held),selected=selected)


if __name__=="__main__":
    write_json(PUB/"S51_AB_VERIFICATION.json",dict(diagnostics=verify_a(),source_screen=verify_b()))

