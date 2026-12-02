"""Verify and archive the completed S49-22TX evaluation without rerunning inference."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from math import isclose
from pathlib import Path
import shutil
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

from audit import HERE, ROLES, read_json, sha, write_csv, write_json
from protocol_22tx import MODELS, authorized, read_csv


def close(stored, computed):
    if stored is None or not isclose(stored,computed,abs_tol=1e-12,rel_tol=0):
        raise ValueError(f"Recalculated metric differs: {stored} vs {computed}")


def archive(execution, bundle):
    run = execution/"s49_22tx_runs"
    dest = HERE/"results_22tx"
    reg, provenance = authorized(execution)
    controller = read_json(execution/"S49_22TX_CONTROLLER_STATUS.json")
    seal, cohort, results = [read_json(run/name) for name in ("seal.json","target_cohort.json","target_results.json")]
    digest = sha(run/"seal.json")
    if controller["status"]!="COMPLETE" or seal["provenance"]!=provenance or any(
            d["seal_sha256"]!=digest for d in (cohort,results)):
        raise ValueError("Incomplete or unbound result")
    fit_ids = {j["id"] for j in reg["jobs"]}
    if not len(fit_ids)==len(results["per_fit"])==len(seal["jobs"])==24 or set(seal["jobs"])!=fit_ids:
        raise ValueError("Missing or duplicate fit")

    dest.mkdir(parents=True,exist_ok=True)
    for name in ("seal.json","target_results.json","target_cohort.json","target_reads.jsonl","source_reads.jsonl"):
        shutil.copyfile(run/name,dest/name)
    for name in ("S49_22TX_CONTROLLER_STATUS.json","S49_22TX_CONTROLLER_STATUS.initial_failure.json"):
        shutil.copyfile(execution/name,dest/name)

    class_ids = reg["physical_tx_ids"]
    coverage = {}
    coverage_rows = []
    for r in cohort["records"]:
        rx, tx, count = r["rx"],r["physical_tx"],len(r["records"])
        if tx!=class_ids[r["label"]] or r["below_coverage"]!=(count<reg["target_low_coverage_below"]):
            raise ValueError("Target label or low-coverage flag differs from registration")
        coverage[rx,tx] = count
        coverage_rows.append({"target_rx":rx,"physical_tx":tx,"packets":count,
                              "below_coverage":r["below_coverage"],"detector_rejections":len(r["rejections"])})
    if set(coverage)!={(rx,tx) for rx in ("RX1","RX2") for tx in class_ids}:
        raise ValueError("Target cohort is not the registered 22-class panel")
    write_csv(dest/"target_coverage.csv",coverage_rows)

    fit_rows = []
    per_tx_rows = []
    grouped = defaultdict(list)
    by_job = {r["job"]["id"]:r for r in results["per_fit"]}
    for job in reg["jobs"]:
        name = job["id"]
        src = run/name
        d = by_job[name]
        for filename,value in seal["jobs"][name].items():
            if sha(src/filename)!=value:
                raise ValueError(f"Sealed artifact changed: {name}/{filename}")
        m = read_json(src/"metrics.json")
        hist = read_csv(src/"history.csv")
        selected = int(min(hist,key=lambda r:float(r["source_val_tx_equal_ce"]))["epoch"])
        if d["job"]!=job or m["job"]!=job or selected!=m["selected_epoch"] or m["steps"]!=job["updates"]:
            raise ValueError(f"Training record mismatch: {name}")
        shell = dest/"fits"/name
        shell.mkdir(parents=True,exist_ok=True)
        for filename in ("history.csv","metrics.json","run_config.json","recovery.jsonl"):
            if (src/filename).is_file():
                shutil.copyfile(src/filename,shell/filename)
        cm = d["confusion_with_nonfinite_prediction_column"]
        counts = [sum(row) for row in cm]
        tp = [cm[i][i] for i in range(len(cm))]
        positives = [sum(row[i] for row in cm) for i in range(len(cm))]
        expected = [coverage[job["target"],tx] for tx in class_ids]
        if counts!=expected or min(counts)==0 or sum(row[-1] for row in cm)!=d["nonfinite_predictions_counted_wrong"]:
            raise ValueError(f"Target coverage or nonfinite count mismatch: {name}")
        close(d["tx_equal_accuracy"],mean(k/n for k,n in zip(tp,counts)))
        close(d["packet_accuracy"],sum(tp)/sum(counts))
        close(d["macro_f1"],mean(2*k/(n+a) for k,n,a in zip(tp,counts,positives)))
        row = {k:job[k] for k in ("id","source","target","seed_label","model","updates")}
        row.update(selected_epoch=selected,target_packets=sum(counts),
                   tx_equal_accuracy_pct=100*d["tx_equal_accuracy"],packet_accuracy_pct=100*d["packet_accuracy"],
                   macro_f1_pct=100*d["macro_f1"],nonfinite_predictions=d["nonfinite_predictions_counted_wrong"])
        fit_rows.append(row)
        grouped[job["source"],job["model"]].append(row)
        for i,tx in enumerate(class_ids):
            per_tx_rows.append({**{k:row[k] for k in ("id","source","target","seed_label","model")},
                                "physical_tx":tx,"target_packets":counts[i],"correct":tp[i],"recall_pct":100*tp[i]/counts[i]})
    write_csv(dest/"per_fit.csv",fit_rows)
    write_csv(dest/"per_tx.csv",per_tx_rows)
    if sum(r["updates"] for r in fit_rows)!=55_200:
        raise ValueError("Total optimizer updates differ from the frozen budget")

    pairs = {(r["source"], r["target"], r["seed_label"], r["model"]):r["tx_equal_accuracy_pct"] for r in fit_rows}
    for r in results["effects"]:
        prefix = (r["source"],r["target"],r["seed_label"])
        close(r["hstem_gain_pp"],pairs[(*prefix, MODELS[0])]-pairs[(*prefix, r["model"])])
    write_csv(dest/"paired_gains.csv",results["effects"])
    directional = {(r["source"],r["model"]):r["paired_mean_pp"] for r in results["directional_effects"]}
    for arm in MODELS[1:]:
        for src in ("RX1","RX2"):
            close(directional[src,arm],mean(r["hstem_gain_pp"] for r in results["effects"]
                                            if r["source"]==src and r["model"]==arm))
        close(results["equal_direction_mean_pp"][arm],mean(directional[src,arm] for src in ("RX1","RX2")))
    log = [json.loads(line) for line in (dest/"target_reads.jsonl").read_text().splitlines()]
    if len(log)!=44 or {(r["rx"],r["physical_tx"]) for r in log}!=set(coverage) or any(
            r["role"]!="target" or (r["start_sample"],r["stop_exclusive"])!=ROLES["target"] for r in log):
        raise ValueError("Target read ledger differs from the registered blocks")

    lines = [
        "# S49-22TX Outdoor_DiffTx 正式实验报告", "",
        f"24/24 项训练完成，共 55,200 次登记更新。全部选定权重、源日志和配置已封存校验。目标评价于 {controller['finished_at']} 结束。",
        "", "## 双向目标结果", "",
        "各方向先平均三个种子，再对两个方向等权。准确率以登记的 22 个物理 TX 等权。",
        "", "| 模型 | RX1→RX2 准确率 | RX2→RX1 准确率 | 双向均值 | 双向 Macro-F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in MODELS:
        values = [mean(r["tx_equal_accuracy_pct"] for r in grouped[src,arm]) for src in ("RX1","RX2")]
        f1 = mean(r["macro_f1_pct"] for src in ("RX1","RX2") for r in grouped[src,arm])
        lines.append(f"| {arm} | {values[0]:.2f}% | {values[1]:.2f}% | {mean(values):.2f}% | {f1:.2f}% |")
    lines += ["", "| HStem 配对增益 | RX1→RX2 | RX2→RX1 | 双向均值 | 正向配对 |",
              "|---|---:|---:|---:|---:|"]
    for arm in MODELS[1:]:
        wins = sum(r["hstem_gain_pp"]>0 for r in results["effects"] if r["model"]==arm)
        lines.append(f"| 相对 {arm} | {directional['RX1',arm]:+.2f} pp | {directional['RX2',arm]:+.2f} pp | "
                     f"{results['equal_direction_mean_pp'][arm]:+.2f} pp | {wins}/6 |")
    lines += [
        "", "## 覆盖与解释", "",
        "RX1 和 RX2 的目标时段分别检出 339 和 337 个窗口，两个方向均覆盖全部 22 类。RX2 的 TX11 有 4 包，低于预登记的 8 包标记线，已保留。24 份目标评价均无非有限预测。",
        "",
        "结果支持渐进式 tokenizer 相对两套长投影控制的平均优势在另一套 LoRa 采集系统中复现。RX1→RX2 的第三个种子上，两套长投影均超过 HStem。共同带宽 Shen-CE 在两个方向均取得更高的三种子均值。这组数据覆盖两台 B210 和满足源覆盖条件的 22 台 TX。种子和包均不用于接收机总体显著性推断。",
        "", "最初一处 Windows 快照替换错误及后续三次同类中断均从有效快照续跑，登记、数据和选模条件一致。按目标分类所得统计和逐 TX 结果完整归档。",
        "", "per_fit.csv 保留每次拟合的准确率、macro-F1 和选定轮次。paired_gains.csv 逐方向和种子报告三项配对差。per_tx.csv 保留真实 TX 的召回。target_results.json 包含混淆矩阵。模型权重保存在本地执行目录，其摘要见 seal.json。"
    ]
    (dest/"S49_22TX_RESULTS.zh-CN.md").write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
    write_json(dest/"verification.json",{"status":"PASS","formal_fits":24,"registered_updates":55200,
               "sealed_fit_files":sum(len(d) for d in seal["jobs"].values()),"seal_sha256":digest,
               "target_blocks":len(log),"recomputed_metrics_from_confusion":True,"new_inference":0})
    bundle.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(bundle,"w",ZIP_DEFLATED,compresslevel=9) as z:
        for path in sorted(dest.rglob("*")):
            if path.is_file():
                z.write(path,path.relative_to(dest).as_posix())
        for name in ("S49_22TX_PROTOCOL.json","S49_22TX_COHORT.csv","archive_22tx.py"):
            z.write(HERE/name,name)
    with ZipFile(bundle) as z:
        if z.testzip() is not None:
            raise IOError("Archive integrity failed")
    (bundle.parent/(bundle.name+".sha256")).write_text(f"{sha(bundle)}  {bundle.name}\n",encoding="ascii",newline="\n")
    shutil.copyfile(dest/"S49_22TX_RESULTS.zh-CN.md",bundle.parent/"S49_22TX_RESULTS.zh-CN.md")
    print(f"Verified 24 fits and {len(log)} target blocks. {bundle}")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution",type=Path,required=True)
    parser.add_argument("--bundle",type=Path,required=True)
    args = parser.parse_args()
    archive(args.execution.resolve(),args.bundle.resolve())
