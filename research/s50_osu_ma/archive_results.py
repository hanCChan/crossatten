"""Recompute S50 metrics from sealed confusion matrices and package the results."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta, timezone
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfile
from statistics import mean, stdev
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

MA = "Ma-Spec-Siamese"
ARMS = ("HStem-MHA", "CM-LP-FR-MHA", "Long-Patch-MHA", MA)
SITES = ("location1", "location2", "location3")
ENVIRONMENTS = ("room", "outdoor", "office")
SEEDS = (5101, 5102, 5103)
FIT_FILES = ("model.pt", "history.csv", "config.json")
PUBLIC_FILES = ("S50_SITE_PER_SEED.csv", "S50_TX_PER_SEED.csv", "S50_PAIRED_DELTAS.csv",
                "S50_SITE_SUMMARY.csv", "S50_INFERENCE_COST.csv", "S50_CONFUSIONS.json",
                "S50_CHECKPOINT_SEAL.json")
LOG_FILES = ("S50_FIT.log", "S50_EVALUATE.log", "S50_STARTUP_ATTEMPT.log")


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+"\n",encoding="utf-8",newline="\n")


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify_training(execution):
    bundle = execution/"frozen"
    root = execution/"runs"
    registration = read_json(bundle/"S50_REGISTRATION.json")
    authority = read_json(execution/"S50_AUTHOR_AUTHORIZATION.json")
    seal = read_json(root/"S50_CHECKPOINT_SEAL.json")
    provenance = {"registration":sha(bundle/"S50_REGISTRATION.json"),
                  "authorization":sha(execution/"S50_AUTHOR_AUTHORIZATION.json")}
    require(authority["author_confirmed"] is True and authority["registration_sha256"]==provenance["registration"]
            and seal["provenance"]==provenance
            and registration["cohort_sha256"]==sha(bundle/"S50_PACKET_FREEZE.json"),
            "Seal, authorization, or cohort hash changed")
    jobs = registration["jobs"]
    require(len(jobs)==len(seal["fits"])==12, "All twelve fits must be sealed")
    fit_rows = []
    for job,snapshot in zip(jobs,seal["fits"],strict=True):
        folder = root/job["id"]
        result = read_json(folder/"result.json")
        require(result==snapshot and result["job"]==job
                and result["status"]=="COMPLETE" and result["provenance"]==provenance,
                f"Invalid sealed result {job['id']}")
        require(result["sealed_sha256"].keys()==set(FIT_FILES),"Unexpected checkpoint evidence")
        for filename,digest in result["sealed_sha256"].items():
            require(sha(folder/filename)==digest, f"Hash mismatch {job['id']}/{filename}")
        history = read_csv(folder/"history.csv")
        epoch = result["selected_epoch"]
        require([int(h["epoch"]) for h in history]==list(range(1,result["epochs_completed"]+1)),
                f"Epoch sequence mismatch {job['id']}")
        losses = [float(h["source_validation_ce"]) for h in history]
        require(epoch==1+losses.index(min(losses)) and result["validation_ce"]==losses[epoch-1],
                f"Source-only checkpoint selection mismatch {job['id']}")
        require(result["updates"]==len(history)*job["updates_per_epoch"]
                and result["updates"]<=job["update_limit"]
                and (job["arm"]==MA or result["updates"]==job["update_limit"]),
                f"Unexpected optimization count {job['id']}")
        if job["arm"]==MA:
            require(len(history)==job["epoch_limit"] or len(history)-epoch==30,
                    f"Unexpected Ma stopping epoch {job['id']}")
        fit_rows.append({"id":job["id"],"model":job["arm"],"seed":job["seed_label"],"parameters":job["parameters"],
                         "epochs_completed":len(history),"selected_epoch":epoch,"updates":result["updates"],
                         "source_validation_accuracy_pct":100*float(history[epoch-1]["source_validation_accuracy"]),
                         "source_validation_ce":losses[epoch-1],"model_sha256":result["sealed_sha256"]["model.pt"]})
    return registration,provenance,fit_rows


def verify_scores(root):
    confusion = read_json(root/"S50_CONFUSIONS.json")
    scores = read_csv(root/"S50_SITE_PER_SEED.csv")
    tx = read_csv(root/"S50_TX_PER_SEED.csv")
    index = {(r["model"],r["location"],int(r["seed"])):r for r in scores}
    tx_index = {(r["model"],r["location"],int(r["seed"]),int(r["tx"])):r for r in tx}
    require(len(confusion)==len(index)==len(scores)==36 and len(tx_index)==len(tx)==360,
            "Incomplete site, seed, or TX coverage")
    precise = []
    for arm in ARMS:
        for seed in SEEDS:
            for site,env in zip(SITES,ENVIRONMENTS,strict=True):
                matrix = confusion[f"{arm}__{seed}__{site}"]
                require(len(matrix)==10 and all(len(row)==10 and all(isinstance(x,int) and x>=0 for x in row)
                                               and sum(row)==40 for row in matrix),
                        "An audited class lacks its frozen 40 packets")
                diagonal = [matrix[i][i] for i in range(10)]
                col_sums = [sum(row[i] for row in matrix) for i in range(10)]
                accuracy = 100*sum(diagonal)/400
                macro_f1 = 100*mean(2*correct/(40+pred) for correct,pred in zip(diagonal,col_sums,strict=True))
                reported = index[arm,site,seed]
                require(reported["environment"]==env and abs(float(reported["accuracy_pct"])-accuracy)<1e-4
                        and abs(float(reported["macro_f1_pct"])-macro_f1)<1e-4,
                        f"Confusion-derived metrics differ at {arm}/{site}/{seed}")
                for i,correct in enumerate(diagonal,1):
                    row = tx_index[arm,site,seed,i]
                    require(int(row["packets"])==40 and int(row["correct"])==correct
                            and abs(float(row["accuracy_pct"])-100*correct/40)<1e-6
                            and row["tx_model"]==("Fipy" if i in (4,5) else "LoPy4"),
                            f"TX recall differs at {arm}/{site}/{seed}/TX{i}")
                precise.append({"model":arm,"location":site,"environment":env,"seed":seed,
                                "accuracy_pct":accuracy,"macro_f1_pct":macro_f1})
    averages = read_csv(root/"S50_SITE_SUMMARY.csv")
    require(len(averages)==12 and len({(r["model"],r["location"]) for r in averages})==12,
            "Incomplete site summary")
    for row in averages:
        site_rows = [r for r in precise if (r["model"],r["location"])==(row["model"],row["location"])]
        require(len(site_rows)==3, "Unexpected model/location in site summary")
        for metric in ("accuracy_pct","macro_f1_pct"):
            scores = [r[metric] for r in site_rows]
            require(abs(float(row[f"mean_{metric}"])-mean(scores))<1e-4
                    and abs(float(row[f"sample_sd_{metric}"])-stdev(scores))<1e-4,
                    "Site-summary mean or sample standard deviation mismatch")
    keyed = {(r["model"],r["location"],r["seed"]):r for r in precise}
    paired = read_csv(root/"S50_PAIRED_DELTAS.csv")
    require(len(paired)==27 and len({(r["control"],r["location"],r["seed"]) for r in paired})==27,
            "Incomplete location-paired delta table")
    for row in paired:
        site,seed = row["location"],int(row["seed"])
        hstem,other = [keyed[m,site,seed] for m in (ARMS[0],row["control"])]
        for metric in ("accuracy","macro_f1"):
            expected = hstem[f"{metric}_pct"]-other[f"{metric}_pct"]
            require(abs(float(row[f"hstem_minus_control_{metric}_pp"])-expected)<1e-4,
                    "Location-paired difference mismatch")
    return precise


def summarize(scores, fits):
    parameters = {row["model"]:row["parameters"] for row in fits}
    grouped = defaultdict(list)
    for row in scores:
        grouped[row["model"],row["seed"]].append(row)
    per_seed = []
    for arm in ARMS:
        for seed in SEEDS:
            sites = grouped[arm,seed]
            per_seed.append({"model":arm,"seed":seed,"parameters":parameters[arm],
                             "equal_site_accuracy_pct":mean(r["accuracy_pct"] for r in sites),
                             "equal_site_macro_f1_pct":mean(r["macro_f1_pct"] for r in sites)})
    all_sites = []
    indexed = {(r["model"],r["seed"]):r for r in per_seed}
    for arm in ARMS:
        rows = [r for r in per_seed if r["model"]==arm]
        acc = [r["equal_site_accuracy_pct"] for r in rows]
        f1 = [r["equal_site_macro_f1_pct"] for r in rows]
        all_sites.append({"model":arm,"accuracy_mean_pct":mean(acc),"accuracy_sd_pp":stdev(acc),
                          "macro_f1_mean_pct":mean(f1),"macro_f1_sd_pp":stdev(f1),"parameters":parameters[arm]})
    paired = []
    for control in ARMS[1:]:
        for seed in SEEDS:
            hstem,other = indexed[ARMS[0],seed],indexed[control,seed]
            paired.append({"control":control,"seed":seed,
                           "hstem_minus_control_equal_site_accuracy_pp":hstem["equal_site_accuracy_pct"]-other["equal_site_accuracy_pct"],
                           "hstem_minus_control_equal_site_macro_f1_pp":hstem["equal_site_macro_f1_pct"]-other["equal_site_macro_f1_pct"]})
    return per_seed,all_sites,paired


def verify_costs(costs):
    require(len(costs)==8 and {(row["model"],int(row["batch"])) for row in costs}
            =={(arm,batch) for arm in ARMS for batch in (1,128)}, "Incomplete inference cost matrix")
    for row in costs:
        require(0<float(row["p50_ms"])<=float(row["p95_ms"])
                and float(row["packets_per_second"])>0 and float(row["torch_peak_allocated_mib"])>0,
                "Invalid latency, throughput, or memory values")


def log_text(path):
    data = path.read_bytes()
    return data.decode("utf-16") if data.startswith((b"\xff\xfe",b"\xfe\xff")) else data.decode("utf-8-sig")


def package(execution, outputs, artifacts, fit_rows):
    outputs.mkdir(parents=True,exist_ok=True)
    fixed = execution/"frozen"
    root = execution/"runs"
    archive = outputs/"S50_OSU_MA_RESULTS.zip"
    temp = archive.with_suffix(".tmp")
    with ZipFile(temp,"w",compression=ZIP_DEFLATED,compresslevel=6,allowZip64=True) as result:
        for path in sorted(artifacts.rglob("*")):
            if path.is_file():
                result.write(path,"results/"+path.relative_to(artifacts).as_posix())
        for name in ("S50_REGISTRATION.json","S50_PACKET_FREEZE.json","S50_RECORDS.csv","S50_COVERAGE.csv",
                     "S50_DUPLICATE_RECORDS.csv","S50_TRAIN_PACKETS.csv","S50_VALIDATION_PACKETS.csv",
                     "S50_LOCATION1_PACKETS.csv","S50_LOCATION2_PACKETS.csv","S50_LOCATION3_PACKETS.csv"):
            result.write(fixed/name,"frozen/"+name)
        result.write(execution/"S50_AUTHOR_AUTHORIZATION.json","authorization/S50_AUTHOR_AUTHORIZATION.json")
        for fit in fit_rows:
            model = root/fit["id"]/"model.pt"
            result.write(model,"weights/"+fit["id"]+"/model.pt",compress_type=ZIP_STORED)
    with ZipFile(temp) as result:
        require(result.testzip() is None,"ZIP CRC check failed")
    temp.replace(archive)
    archive.with_suffix(".zip.sha256").write_text(f"{sha(archive)}  {archive.name}\n",encoding="ascii")
    return archive


def report(path, proof, scores, fits, all_sites, paired, costs, figure):
    grouped = defaultdict(list)
    for row in scores:
        grouped[row["model"],row["location"]].append(row)
    cells = [
        "# S50 OSU LoRa 单 B210 跨位置实验报告",
        "",
        f"**12/12 次训练及统一评价已完成。** 共执行 {proof['updates']:,} 次优化更新，登记上限为 {proof['update_limit']:,} 次。四种模型共用 4,000 个训练包、400 个源验证包和三个各 400 包的测试位置。运行采用 c3c7e65 对应的冻结登记。",
        "",
        "## 识别结果",
        "",
        "位置列为三种子准确率均值。等权结果先在每个种子内对三个位置等权，再计算三种子的均值和样本标准差。标准差单位为百分点。",
        "",
        "| 模型 | 室内房间 | 室外 | 办公室 | 三位置准确率 | 三位置 Macro-F1 | 参数量 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in all_sites:
        arm = row["model"]
        values = [mean(x["accuracy_pct"] for x in grouped[arm,site]) for site in SITES]
        sites = " | ".join(f"{v:.2f}%" for v in values)
        cells.append(f"| {arm} | {sites} | {row['accuracy_mean_pct']:.2f}% ± {row['accuracy_sd_pp']:.2f} | "
                     f"{row['macro_f1_mean_pct']:.2f}% ± {row['macro_f1_sd_pp']:.2f} | {row['parameters']:,} |")
    cells.extend(["","| HStem 对照 | 三位置准确率配对差值（pp，均值 ± SD） | 三位置 Macro-F1 配对差值（pp，均值 ± SD） |",
                  "|---|---:|---:|"])
    for arm in ARMS[1:]:
        items = [r for r in paired if r["control"]==arm]
        a = [r["hstem_minus_control_equal_site_accuracy_pp"] for r in items]
        f = [r["hstem_minus_control_equal_site_macro_f1_pp"] for r in items]
        cells.append(f"| {arm} | {mean(a):+.2f} ± {stdev(a):.2f} | {mean(f):+.2f} ± {stdev(f):.2f} |")
    hstem,ma = all_sites[0],all_sites[-1]
    ratio = 100*hstem["parameters"]/ma["parameters"]
    cells.extend(["",f"HStem 参数量为本地 Ma 的 {ratio:.2f}%。三种 Tokenizer 共用输入和优化控制。"
                 "Ma 对比覆盖各自的输入表示、带宽访问、增强和训练目标。",
                 "","## Ma Figure 10 发表参考","",
                 "| 方法 | 室内房间 | 室外 | 办公室 | 三位置等权均值 |","|---|---:|---:|---:|---:|"])
    published = defaultdict(list)
    for row in figure:
        published[row["method"]].append(float(row["accuracy_pct_from_vector"]))
    for method,values in published.items():
        require(len(values)==3,"Incomplete Figure 10 reference")
        cells.append(f"| {method} | "+" | ".join(f"{v:.2f}%" for v in [*values,mean(values)])+" |")
    paper_reference = published["Spec + Siamese"]
    gaps = [mean(r["accuracy_pct"] for r in grouped[MA,site])-ref
            for site,ref in zip(SITES,paper_reference,strict=True)]
    cells.extend(["",f"本地 Ma 相对发表的 Spec + Siamese 准确率差值依位置为 {gaps[0]:+.2f}、{gaps[1]:+.2f}、{gaps[2]:+.2f} pp，三个位置等权差值为 {mean(gaps):+.2f} pp。"])
    cells.extend(["","本地训练包来自公开 OSU 记录，原论文未给出逐包索引。Figure 10 用于标示发表水平。"
                  "同数据协议下的直接对比使用本报告的本地 Ma。 [Ma Figure 10](https://arxiv.org/pdf/2512.12070v1#page=10)",
                  "","## 实测推理成本","",
                  f"设备为 {costs[0]['hardware']}。输入为 GPU 常驻、长度为 8,192 的合成 IQ，计时至 logits 可用。每个模型和批大小预热 12 次，读取 60 次同步计时。使用 FP32 并关闭 TF32。显存为 PyTorch 峰值分配，吞吐用平均批耗时计算。",
                  "","| 模型 | 批大小 | 参数量 | p50（ms） | p95（ms） | 吞吐（包/s） | 峰值显存（MiB） |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    params = {r["model"]:r["parameters"] for r in all_sites}
    for row in costs:
        cells.append(f"| {row['model']} | {row['batch']} | {params[row['model']]:,} | {float(row['p50_ms']):.3f} | "
                     f"{float(row['p95_ms']):.3f} | {float(row['packets_per_second']):,.1f} | "
                     f"{float(row['torch_peak_allocated_mib']):.2f} |")
    by_cost = {(r["model"],int(r["batch"])):r for r in costs}
    h128,m128 = [by_cost[arm,128] for arm in (ARMS[0],MA)]
    h1,m1 = [by_cost[arm,1] for arm in (ARMS[0],MA)]
    bulk = float(h128["packets_per_second"])/float(m128["packets_per_second"])
    single = float(h1["p95_ms"])/float(m1["p95_ms"])
    cells.extend(["",f"HStem 的 B128 吞吐为本地 Ma 的 {bulk:.2f} 倍。B1 p95 耗时为本地 Ma 的 {single:.2f} 倍。"])
    cells.extend(["","## 训练与检查点","",
                  "每组按干净源验证交叉熵的最早最低轮封存。Ma 按登记的验证规则减半学习率，并在达到停止条件时结束。"
                  "统一评价前已复核全部 12 组权重、源日志和配置。","",
                  "| 模型 | 种子 | 完成 epoch | 封存 epoch | 更新 | 封存轮源验证准确率 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for row in fits:
        cells.append(f"| {row['model']} | {row['seed']} | {row['epochs_completed']} | {row['selected_epoch']} | "
                     f"{row['updates']:,} | {row['source_validation_accuracy_pct']:.2f}% |")
    cells.extend(["","首次启动时，注册指纹中的 MixStyle 模块尚未加载，原校验在任何拟合前拦截。"
                  "正式运行显式导入该已登记模块，通过同一校验后进入冻结训练与评价入口。","",
                  "## 数据和证据范围","",
                  "源训练与验证使用不同包事件，有 6 份共用采集记录。位置数据有历史研究暴露。Device4 和 Device5 为 FiPy，其余八台为 LoPy4。"
                  "逐设备召回与混淆矩阵随结果提供。种子标准差反映相同包集合上三次拟合的波动。","",
                  "此前 S49 的双 RX、22 类 Outdoor_DiffTx 结果在 e96fa7a 封存，HStem 双向均值为 27.40%。"
                  "S50 的采集子集、设备组成、样本量和同步共同变化，跨协议差值无法分辨各因素的作用。","",
                  "逐位置和逐种子的准确率及 Macro-F1 见 [位置结果](S50_SITE_PER_SEED.csv)。"
                  "逐设备召回见 [逐设备结果](S50_TX_PER_SEED.csv)。"
                  "每个种子和位置的 10×10 混淆矩阵见 [混淆矩阵](S50_CONFUSIONS.json)。","",
                  f"归档时间为 {proof['archived_at']}。训练登记 SHA-256 为 {proof['registration_sha256']}。",""])
    if (path.parent/"S50_DIAGNOSTICS.zh-CN.md").is_file():
        cells.extend(["现有权重、预测与同步统计见 [结果诊断](S50_DIAGNOSTICS.zh-CN.md)。",""])
    path.write_text("\n".join(cells),encoding="utf-8",newline="\n")


def collect(execution, artifacts, outputs, figure):
    root = execution/"runs"
    registration,provenance,fits = verify_training(execution)
    scores = verify_scores(root)
    per_seed,all_sites,paired = summarize(scores,fits)
    costs = read_csv(root/"S50_INFERENCE_COST.csv")
    verify_costs(costs)
    proof = {"archived_at":now(),"formal_fits":len(fits),"updates":sum(r["updates"] for r in fits),
             "update_limit":registration["maximum_updates"],"registration_sha256":provenance["registration"],
             "authorization_sha256":provenance["authorization"],"all_site_seed_metrics_verified":len(scores),
             "tx_recalls_verified":360,"confusion_matrices_verified":36,"inference_measurements_verified":len(costs)}
    artifacts.mkdir(parents=True,exist_ok=True)
    for name in PUBLIC_FILES:
        copyfile(root/name,artifacts/name)
    for name in LOG_FILES:
        source = execution/name
        if source.is_file():
            folder = artifacts/"logs"
            folder.mkdir(exist_ok=True)
            (folder/name.replace(".log",".txt")).write_text(log_text(source),encoding="utf-8",newline="\n")
    for fit in fits:
        folder = artifacts/"fits"/fit["id"]
        folder.mkdir(parents=True,exist_ok=True)
        for name in ("result.json","history.csv","config.json"):
            copyfile(root/fit["id"]/name,folder/name)
    copyfile(figure,artifacts/"S50_PUBLISHED_FIGURE10.csv")
    write_csv(artifacts/"S50_EQUAL_SITE_PER_SEED.csv",per_seed)
    write_csv(artifacts/"S50_EQUAL_SITE_SUMMARY.csv",all_sites)
    write_csv(artifacts/"S50_EQUAL_SITE_PAIRED_DELTAS.csv",paired)
    write_csv(artifacts/"S50_FIT_SUMMARY.csv",fits)
    write_json(artifacts/"S50_VERIFICATION.json",proof)
    report(artifacts/"S50_RESULTS.zh-CN.md",proof,scores,fits,all_sites,paired,costs,read_csv(figure))
    print(str(package(execution,outputs,artifacts,fits)),flush=True)
    print(json.dumps(proof),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("execution","artifacts","outputs","figure"):
        parser.add_argument("--"+name,type=Path,required=True)
    collect(**vars(parser.parse_args()))
