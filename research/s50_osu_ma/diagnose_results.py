"""Use only the sealed S50 weights to diagnose a low absolute result."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch

from archive_results import ARMS, ENVIRONMENTS, SITES, read_csv, read_json, require, summarize, verify_scores, verify_training, write_csv
from run_experiment import ROOT, build, load_arrays, predict, verify_cohort


def physical_ledgers(bundle, arrays):
    train = read_csv(bundle/arrays["train"]["ledger"])
    source = defaultdict(list)
    for row in train:
        source[int(row["tx"])].append(float(row["cfo_hz"]))
    medians = {tx:median(values) for tx,values in source.items()}
    target_rows = {}
    for site in SITES:
        rows = read_csv(bundle/arrays[site]["ledger"])
        values = np.array([float(row["cfo_hz"])-medians[int(row["tx"])] for row in rows])
        residual = np.array([abs(float(row["refined_residual_samples"])) for row in rows])
        timing_cut = np.quantile(residual,[.25,.5,.75])
        cfo_cut = np.quantile(np.abs(values),[.25,.5,.75])
        target_rows[site] = [
            {"tx":int(row["tx"]),"tx_model":"Fipy" if int(row["tx"]) in (4,5) else "LoPy4",
             "iq_sha256":row["iq_sha256"],"cfo_hz":float(row["cfo_hz"]),"cfo_minus_source_tx_median_hz":values[i],
             "abs_sync_residual_samples":residual[i],"detector_shift_samples":int(row["shift_samples"]),
             "residual_quartile":1+int(np.searchsorted(timing_cut,residual[i],side="right")),
             "abs_cfo_shift_quartile":1+int(np.searchsorted(cfo_cut,abs(values[i]),side="right"))}
            for i,row in enumerate(rows)]
    return medians,target_rows


def sealed_predictions(execution, jobs, arrays, physical):
    root = execution/"runs"
    expected = read_json(root/"S50_CONFUSIONS.json")
    target = load_arrays(execution/"target",SITES,arrays)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = []
    for job in jobs:
        arm = job["arm"]
        model = build(arm,job["seed"])
        model.load_state_dict(torch.load(root/job["id"]/"model.pt",weights_only=True,map_location="cpu"))
        model.cuda()
        for site,env in zip(SITES,ENVIRONMENTS,strict=True):
            iq,label = target[site]
            scores = predict(model,arm,iq)
            pred = scores.argmax(1)
            matrix = torch.bincount(10*label+pred,minlength=100).reshape(10,10).cpu().tolist()
            require(matrix==expected[f"{job['id']}__{site}"],f"Sealed predictions differ for {job['id']}/{site}")
            identity = {"model":arm,"seed":job["seed_label"],"location":site,"environment":env}
            for actual,guess,attrs in zip(label.cpu().tolist(),pred.cpu().tolist(),physical[site],strict=True):
                require(actual+1==attrs["tx"],"Frozen dataset row order changed")
                rows.append({**identity,**attrs,"pred_tx":guess+1,"correct":int(actual==guess)})
        del model
    return rows


def stratify(rows):
    groups = defaultdict(list)
    for row in rows:
        for key in ("tx_model","residual_quartile","abs_cfo_shift_quartile"):
            groups[row["model"],row["location"],row["environment"],key,row[key]].append(row)
    return [{"model":model,"location":site,"environment":env,"grouping":key,"level":level,
             "distinct_packets":len({r["iq_sha256"] for r in values}),
             "seed_packet_decisions":len(values),"accuracy_pct":100*mean(r["correct"] for r in values)}
            for (model,site,env,key,level),values in sorted(groups.items())]


def notes(path, stratified, per_seed, fits, phys, predictions):
    hstem = ARMS[0]
    lines = [
        "# S50 封存权重诊断",
        "",
        "HStem 或本地 Ma 的三位置准确率低于 90%，因此对原登记结果补作封存权重、逐包预测和物理统计诊断。"
        "逐包重算得到与正式评价完全相同的 36 张混淆矩阵。",
        "",
        "| 模型 | 封存轮源验证准确率 | 三位置平均准确率 | 源验证至测试差值（pp） |",
        "|---|---:|---:|---:|",
    ]
    for arm in ARMS:
        val = mean(r["source_validation_accuracy_pct"] for r in fits if r["model"]==arm)
        test = mean(r["equal_site_accuracy_pct"] for r in per_seed if r["model"]==arm)
        lines.append(f"| {arm} | {val:.2f}% | {test:.2f}% | {test-val:+.2f} |")
    lines.extend(["","| HStem 测试位置 | FiPy 准确率 | LoPy4 准确率 | 定时残差中位数（点） | 与同 TX 源 CFO 中位数的绝对偏差中位数（Hz） |",
                  "|---|---:|---:|---:|---:|"])
    for site,env in zip(SITES,ENVIRONMENTS,strict=True):
        board = {r["level"]:r["accuracy_pct"] for r in stratified
                 if r["model"]==hstem and r["location"]==site and r["grouping"]=="tx_model"}
        timing = median(r["abs_sync_residual_samples"] for r in phys[site])
        cfo = median(abs(r["cfo_minus_source_tx_median_hz"]) for r in phys[site])
        lines.append(f"| {env} | {board['Fipy']:.2f}% | {board['LoPy4']:.2f}% | {timing:.3f} | {cfo:.2f} |")
    lines.extend(["","硬件分组仅描述这两台 FiPy 和八台 LoPy4。定时残差是去斜频率估计的剩余偏差。"
                  "CFO 偏移是相对于同设备训练包中位数的差值。分位组在各位置内部按物理量计算，弱信号、设备与信道等因素仍可能共同影响分类。",
                  "分组精度合并三种子的同包决策用于描述，缺少独立干预来归因。",
                  "",
                  "| 位置 | HStem 残差较小四分位 | HStem 残差较大四分位 | HStem CFO 偏差较小四分位 | HStem CFO 偏差较大四分位 |",
                  "|---|---:|---:|---:|---:|"])
    for site,env in zip(SITES,ENVIRONMENTS,strict=True):
        cells = {(r["grouping"],r["level"]):r["accuracy_pct"] for r in stratified
                 if r["model"]==hstem and r["location"]==site}
        columns = [cells.get((key,level)) for key in ("residual_quartile","abs_cfo_shift_quartile") for level in (1,4)]
        lines.append(f"| {env} | "+" | ".join("—" if v is None else f"{v:.2f}%" for v in columns)+" |")
    per_tx = defaultdict(list)
    for row in predictions:
        per_tx[row["model"],row["location"],row["tx"]].append(row)
    lines.extend(["","| 位置 | HStem 低于 50% 的 TX | HStem 召回 | 本地 Ma 召回 | HStem 最常见误判 |",
                  "|---|---:|---:|---:|---|"])
    for site,env in zip(SITES,ENVIRONMENTS,strict=True):
        for tx in range(1,11):
            selected = per_tx[hstem,site,tx]
            recall = 100*mean(row["correct"] for row in selected)
            if recall >= 50:
                continue
            errors = Counter(row["pred_tx"] for row in selected if not row["correct"])
            guessed,count = min(errors.items(),key=lambda item:(-item[1],item[0]))
            ref = 100*mean(row["correct"] for row in per_tx[ARMS[-1],site,tx])
            lines.append(f"| {env} | TX{tx} | {recall:.2f}% | {ref:.2f}% | TX{guessed}（{count} 次） |")
    lines.extend(["",
                  "源验证与训练共用 6 份采集记录的不同包事件，源验证到测试的差值同时包含采集、位置和信道差异。",
                  "完整数据见 [逐包预测](S50_DIAGNOSTIC_PREDICTIONS.csv)、[分层统计](S50_DIAGNOSTIC_STRATA.csv) 和 [源 CFO 中位数](S50_SOURCE_TX_CFO.csv)。",""])
    path.write_text("\n".join(lines),encoding="utf-8",newline="\n")


def diagnose(execution, artifacts):
    root = execution/"runs"
    bundle = execution/"frozen"
    registration,_,fits = verify_training(execution)
    per_seed,summary,_ = summarize(verify_scores(root),fits)
    if min(summary[0]["accuracy_mean_pct"],summary[-1]["accuracy_mean_pct"])>=90.:
        print("S50 low-accuracy diagnostic not triggered",flush=True)
        return
    for relative,digest in registration["code_sha256"].items():
        current = sha256((ROOT/relative).read_text(encoding="utf-8").encode()).hexdigest()
        require(current==digest,f"Registered inference code changed: {relative}")
    arrays = verify_cohort(bundle,bundle/"S50_PACKET_FREEZE.json")
    medians,physical = physical_ledgers(bundle,arrays)
    rows = sealed_predictions(execution,registration["jobs"],arrays,physical)
    require(len(rows)==14400,"Incomplete per-packet prediction diagnostics")
    strata = stratify(rows)
    artifacts.mkdir(parents=True,exist_ok=True)
    write_csv(artifacts/"S50_DIAGNOSTIC_PREDICTIONS.csv",rows)
    write_csv(artifacts/"S50_DIAGNOSTIC_STRATA.csv",strata)
    write_csv(artifacts/"S50_SOURCE_TX_CFO.csv",[{"tx":tx,"median_cfo_hz":cfo} for tx,cfo in sorted(medians.items())])
    notes(artifacts/"S50_DIAGNOSTICS.zh-CN.md",strata,per_seed,fits,physical,rows)
    print("S50 sealed diagnostics verified",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("execution","artifacts"):
        parser.add_argument("--"+name,type=Path,required=True)
    diagnose(**vars(parser.parse_args()))
