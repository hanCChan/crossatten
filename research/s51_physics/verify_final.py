"""Reconstruct S51-C outcomes from frozen packet decisions and weight seals."""
from statistics import mean, stdev
import gzip
import math
import numpy as np
import pandas as pd

from physical import ARMS, MA
from cohort import HERE, BASE, PUB, SITES
from train_final import FINAL
from evaluate_final import RESULTS, CFO, final_seal
from run_experiment import read_json, sha, write_csv, write_json


def require(value,message):
    if not value:
        raise ValueError(message)


def verify():
    jobs,fits = final_seal()
    for job,fit in zip(jobs,fits,strict=True):
        h = pd.read_csv(FINAL/job["id"]/"history.csv")
        require(len(h)==200 and h.epoch.tolist()==list(range(1,201)),"Invalid history")
        require(fit["selected_epoch"]==int(h.source_validation_ce.idxmin()+1),"Incorrect selection")
        require(math.isclose(fit["validation_ce"],h.source_validation_ce.min(),abs_tol=1e-12),"Checkpoint CE mismatch")
        require(fit["updates"]==12600 and fit["training_views"]==1600000,"Update/view mismatch")
    p = pd.read_csv(RESULTS/"S51_C_PREDICTIONS.csv")
    metrics = pd.read_csv(RESULTS/"S51_C_SITE_PER_SEED.csv")
    recalls = pd.read_csv(RESULTS/"S51_C_TX_PER_SEED.csv")
    flips = pd.read_csv(RESULTS/"S51_C_ERROR_FLIPS.csv")
    confusion = read_json(RESULTS/"S51_C_CONFUSIONS.json")
    require(len(p)==10800 and len(metrics)==27 and len(recalls)==270 and len(flips)==297,"Incomplete target rows")
    require(not p.duplicated(["model","seed","location","packet_index"]).any(),"Duplicate decisions")
    require(p.correct.eq(p.tx.eq(p.pred_tx).astype(int)).all(),"Incorrect correctness flag")
    old = pd.read_csv(HERE.parent/"s50_osu_ma/results/S50_DIAGNOSTIC_PREDICTIONS.csv")
    key = ["model","seed","location","iq_sha256"]
    joined = p.merge(old[key+["pred_tx","correct"]],on=key,validate="one_to_one",suffixes=("","_reference"))
    require(len(joined)==len(p),"Missing S50 baseline packet reference")
    require(joined.old_pred_tx.eq(joined.pred_tx_reference).all() and joined.old_correct.eq(joined.correct_reference).all(),
            "S50 baseline decisions differ")
    for (arm,seed,site),g in p.groupby(["model","seed","location"]):
        matrix = np.zeros((10,10),dtype=np.int64)
        np.add.at(matrix,(g.tx.to_numpy()-1,g.pred_tx.to_numpy()-1),1)
        require(np.array_equal(matrix,confusion[f"{arm}__{seed}__{site}"]),"Confusion matrix mismatch")
        require(np.array_equal(matrix.sum(1),np.full(10,40)),"Class support mismatch")
        accuracy = 100*matrix.diagonal().sum()/matrix.sum()
        f1 = 100*(2*matrix.diagonal()/(matrix.sum(0)+matrix.sum(1))).mean()
        row = metrics[(metrics.model==arm)&(metrics.seed==seed)&(metrics.location==site)].iloc[0]
        require(np.allclose((row.accuracy_pct,row.macro_f1_pct),(accuracy,f1),atol=1e-5),"Metric mismatch")
        for tx in (None,*range(1,11)):
            t = g if tx is None else g[g.tx==tx]
            found = flips[(flips.model==arm)&(flips.seed==seed)&(flips.location==site)&
                          (flips.tx.astype(str)==("all" if tx is None else str(tx)))].iloc[0]
            recovered = int(((t.old_correct==0)&(t.correct==1)).sum())
            lost = int(((t.old_correct==1)&(t.correct==0)).sum())
            require((found.wrong_to_correct,found.correct_to_wrong)==(recovered,lost),"Error flip mismatch")
            require(recovered-lost==int(t.correct.sum()-t.old_correct.sum()),"Flip conservation failed")
            if tx:
                rec = recalls[(recalls.model==arm)&(recalls.seed==seed)&(recalls.location==site)&(recalls.tx==tx)].iloc[0]
                require((rec.packets,rec.correct)==(len(t),t.correct.sum()),"Per-device recall mismatch")
    cfo = pd.read_csv(RESULTS/"S51_C_CFO_PER_SEED.csv")
    cfo_tx = pd.read_csv(RESULTS/"S51_C_CFO_PER_TX.csv")
    require(len(cfo)==108 and len(cfo_tx)==1080,"Incomplete CFO cells")
    for seed in (5101,5102,5103):
        packets = pd.read_csv(FINAL/f"HStem-MHA__{seed}_cfo.csv.gz")
        require(len(packets)==14400 and not packets.duplicated(["site","intervention","packet_index"]).any(),"CFO rows incomplete")
        packets["correct"] = packets.tx.eq(packets.prediction).astype(int)
        packets["new_errors"] = (packets.tx.eq(packets.clean_prediction)&packets.tx.ne(packets.prediction)).astype(int)
        packets["recovered"] = (packets.tx.ne(packets.clean_prediction)&packets.tx.eq(packets.prediction)).astype(int)
        packets["changed_prediction"] = packets.prediction.ne(packets.clean_prediction).astype(int)
        packets["margin_change"] = packets.margin-packets.clean_margin
        packets["drift_to_separation"] = packets.feature_drift/packets.source_separation
        for group_keys,table in ((["site","intervention"],cfo),(["site","intervention","tx"],cfo_tx)):
            refs = table[table.seed==seed].set_index(group_keys).sort_index()
            grouped = packets.groupby(group_keys,sort=True)
            require(list(refs.index)==list(grouped.size().index),"CFO index mismatch")
            counts = ["correct","new_errors","recovered","changed_prediction"]
            require(np.array_equal(refs[counts],grouped[counts].sum()),"CFO decision counts mismatch")
            require(np.allclose(refs[["margin_change","drift_to_separation"]],
                                grouped[["margin_change","drift_to_separation"]].mean(),atol=3e-5),"CFO feature/margin mismatch")
        clean = packets[(packets.intervention=="clean")&packets.site.isin(SITES)].rename(columns={"site":"location"})
        target = p[(p.model==ARMS[0])&(p.seed==seed)]
        linked = target.merge(clean,on=["location","packet_index","tx"],validate="one_to_one")
        require(len(linked)==1200 and linked.pred_tx.eq(linked.prediction).all(),"CFO clean predictions mismatch")
    costs = pd.read_csv(RESULTS/"S51_C_INFERENCE.csv")
    require(len(costs)==8 and set(zip(costs.model,costs.batch))=={(arm,b) for arm in ARMS for b in (1,128)},
            "Incomplete inference costs")
    report = dict(formal_fits=9,epochs=1800,updates=sum(f["updates"] for f in fits),
                  training_views=sum(f["training_views"] for f in fits),target_predictions=len(p),
                  target_site_seed_cells=len(metrics),per_tx_recalls=len(recalls),confusions=len(confusion),
                  cfo_packet_decisions=43200,cfo_site_seed_cells=len(cfo),cfo_tx_cells=len(cfo_tx),
                  inference_rows=len(costs),seal_sha256=sha(FINAL/"S51_C_CHECKPOINT_SEAL.json"))
    write_json(RESULTS/"S51_C_VERIFICATION.json",report)
    print("S51-C verification complete",report,flush=True)


def summarize():
    current = pd.read_csv(RESULTS/"S51_C_SITE_PER_SEED.csv")
    baseline = pd.read_csv(HERE.parent/"s50_osu_ma/results/S50_SITE_PER_SEED.csv")
    old = baseline.copy()
    old["version"] = "S50"
    new = current.copy()
    new["version"] = "S51-A2"
    all_rows = pd.concat((old,new),ignore_index=True)
    all_rows.to_csv(RESULTS/"S51_C_ALL_SITE_PER_SEED.csv",index=False,lineterminator="\n")
    seed_average = all_rows.groupby(["version","model","seed"],sort=False)[["accuracy_pct","macro_f1_pct"]].mean().reset_index()
    seed_average.to_csv(RESULTS/"S51_C_EQUAL_SITE_PER_SEED.csv",index=False,lineterminator="\n")
    means = []
    for (version,model),g in seed_average.groupby(["version","model"],sort=False):
        means.append(dict(version=version,model=model,accuracy_mean_pct=g.accuracy_pct.mean(),
                          accuracy_seed_sd_pp=g.accuracy_pct.std(ddof=1),macro_f1_mean_pct=g.macro_f1_pct.mean(),
                          macro_f1_seed_sd_pp=g.macro_f1_pct.std(ddof=1)))
    write_csv(RESULTS/"S51_C_EQUAL_SITE_SUMMARY.csv",means)
    sites = all_rows.groupby(["version","model","location","environment"],sort=False)[["accuracy_pct","macro_f1_pct"]].agg(["mean","std"])
    sites.columns = ["_".join(t) for t in sites.columns]
    sites.reset_index().to_csv(RESULTS/"S51_C_SITE_SUMMARY.csv",index=False,lineterminator="\n")
    comparisons = []
    for (version,model),g in seed_average.groupby(["version","model"],sort=False):
        if version=="S51-A2" and model==ARMS[0]:
            continue
        h = seed_average[(seed_average.version=="S51-A2")&(seed_average.model==ARMS[0])].set_index("seed")
        ref = g.set_index("seed")
        for seed in h.index:
            comparisons.append(dict(reference_version=version,reference_model=model,seed=seed,
                                    hstem_minus_reference_accuracy_pp=h.loc[seed,"accuracy_pct"]-ref.loc[seed,"accuracy_pct"],
                                    hstem_minus_reference_f1_pp=h.loc[seed,"macro_f1_pct"]-ref.loc[seed,"macro_f1_pct"]))
    write_csv(RESULTS/"S51_C_PAIRED_GAINS.csv",comparisons)
    prior = pd.read_csv(PUB/"S51_A_PER_SEED.csv")
    prior = prior[(prior.model==ARMS[0])&prior.intervention.isin(["clean",*(f"cfo_{hz}" for hz in CFO)])].copy()
    prior["version"] = "S50"
    now = pd.read_csv(RESULTS/"S51_C_CFO_PER_SEED.csv")
    now["version"] = "S51-A2"
    columns = ["version","seed","site","intervention","n","correct","clean_correct","new_errors","recovered",
               "changed_prediction","accuracy_pct","mean_margin","margin_change","mean_feature_drift",
               "mean_source_separation","drift_to_separation","drift_exceeds_separation_pct"]
    both = pd.concat((prior[columns],now[columns]),ignore_index=True)
    both["flip_pct"] = 100*both.changed_prediction/both.n
    both["correct_to_error_pct"] = 100*both.new_errors/both.clean_correct
    both["hz"] = both.intervention.str.replace("cfo_","").replace("clean","0").astype(int)
    both.groupby(["version","site","hz"]).mean(numeric_only=True).reset_index().to_csv(
        RESULTS/"S51_C_CFO_COMPARISON.csv",index=False,lineterminator="\n")
    robustness = []
    for (version,seed,site),g in both.groupby(["version","seed","site"]):
        clean = g[g.hz==0].iloc[0]
        scan = g[g.hz!=0]
        signed = g.set_index("hz").accuracy_pct
        robustness.append(dict(version=version,seed=seed,site=site,clean_accuracy_pct=clean.accuracy_pct,
                               mean_perturbed_accuracy_pct=scan.accuracy_pct.mean(),
                               signed_mean_drop_pp=clean.accuracy_pct-scan.accuracy_pct.mean(),
                               mean_prediction_flip_pct=scan.flip_pct.mean(),
                               mean_correct_to_error_pct=scan.correct_to_error_pct.mean(),
                               plus25_minus_minus25_pp=signed.loc[25]-signed.loc[-25],
                               abs_plus25_minus_minus25_pp=abs(signed.loc[25]-signed.loc[-25])))
    write_csv(RESULTS/"S51_C_CFO_ROBUSTNESS.csv",robustness)


if __name__=="__main__":
    verify()
    summarize()
