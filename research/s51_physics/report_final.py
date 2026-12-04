"""Archive the verified S51-C results and describe every registered comparison."""
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import file_digest

import pandas as pd
from physical import ARMS, MA, HERE
from cohort import BASE, BUNDLE, OUT, PUB
from train_final import FINAL
from evaluate_final import RESULTS, final_seal
from run_experiment import read_json, sha

LABELS = dict(zip(ARMS,("HStem","CM-LP-FR","Long-Patch","Ma Spec+Siamese")))
SITES = {"location1":"室内","location2":"室外","location3":"办公室","validation":"源验证"}


def table(columns,rows):
    return ["| "+" | ".join(columns)+" |","|"+"|".join("---" for _ in columns)+"|",
            *["| "+" | ".join(map(str,row))+" |" for row in rows],""]


def describe():
    jobs,fits = final_seal()
    summary = pd.read_csv(RESULTS/"S51_C_EQUAL_SITE_SUMMARY.csv")
    sites = pd.read_csv(RESULTS/"S51_C_SITE_SUMMARY.csv")
    gains = pd.read_csv(RESULTS/"S51_C_PAIRED_GAINS.csv")
    recalls = pd.read_csv(RESULTS/"S51_C_TX_PER_SEED.csv")
    flips = pd.read_csv(RESULTS/"S51_C_ERROR_FLIPS.csv")
    cfo = pd.read_csv(RESULTS/"S51_C_CFO_COMPARISON.csv")
    robust = pd.read_csv(RESULTS/"S51_C_CFO_ROBUSTNESS.csv")
    cost = pd.read_csv(RESULTS/"S51_C_INFERENCE.csv")
    old_recall = pd.read_csv(HERE.parent/"s50_osu_ma/results/S50_TX_PER_SEED.csv")
    h = summary[(summary.version=="S51-A2")&(summary.model==ARMS[0])].iloc[0]
    ma = summary[(summary.version=="S50")&(summary.model==MA)].iloc[0]
    old = summary[(summary.version=="S50")&(summary.model==ARMS[0])].iloc[0]
    def site_value(version,model,site):
        return sites[(sites.version==version)&(sites.model==model)&(sites.location==site)].iloc[0].accuracy_pct_mean
    clean_out = site_value("S51-A2",ARMS[0],"location2")
    ref_out = site_value("S50",MA,"location2")
    lines = [
        "# S51-C · A2 物理增强完整配对训练","",
        "**9/9 次完整训练和封存后的统一评价已完成。** 三个 Tokenizer 各运行三个固定种子，全部 200 轮，每轮 63 次更新，共 113,400 次优化更新、14,400,000 个训练增强视图。选型沿用 S51-B 登记的 A2。",
        "",
        f"A2-HStem 三位置等权准确率 **{h.accuracy_mean_pct:.2f}% ± {h.accuracy_seed_sd_pp:.2f} pp**，Macro-F1 **{h.macro_f1_mean_pct:.2f}% ± {h.macro_f1_seed_sd_pp:.2f} pp**。"
        f"相对 S50 HStem 提高 **{h.accuracy_mean_pct-old.accuracy_mean_pct:+.2f} pp**，相对封存的本地 Ma 为 **{h.accuracy_mean_pct-ma.accuracy_mean_pct:+.2f} pp**。"
        f"室外准确率为 **{clean_out:.2f}%**，相对本地 Ma 为 **{clean_out-ref_out:+.2f} pp**。",
        "",
        f"办公室准确率由 {site_value('S50',ARMS[0],'location3'):.2f}% 降至 {site_value('S51-A2',ARMS[0],'location3'):.2f}%。"
        f"A2 条件下 HStem 对 CM-LP-FR 和 Long-Patch 的三位置准确率差分别为 "
        f"{h.accuracy_mean_pct-summary[(summary.version=='S51-A2')&(summary.model==ARMS[1])].iloc[0].accuracy_mean_pct:+.2f} 和 "
        f"{h.accuracy_mean_pct-summary[(summary.version=='S51-A2')&(summary.model==ARMS[2])].iloc[0].accuracy_mean_pct:+.2f} pp。"
        "这些结果同时显示室外识别与频偏稳定性的收益、办公室判别性的损失，以及结构比较对训练条件的依赖。",
        "","## 三位置与完整方法比较","",
        "位置结果为三个种子准确率均值。三位置均值先在每个种子内等权，再报告三个种子均值与样本标准差。种子表示固定记录上的训练波动。Ma 直接复用 S50 的原始权重评价结果。",""
    ]
    rows=[]
    for version,model in [("S51-A2",arm) for arm in ARMS[:3]]+[("S50",ARMS[0]),("S50",MA)]:
        t = summary[(summary.version==version)&(summary.model==model)].iloc[0]
        params = next((j["parameters"] for j in jobs if j["arm"]==model),13935882)
        rows.append([version+" "+LABELS[model],*(f"{site_value(version,model,site):.2f}" for site in list(SITES)[:3]),
                     f"{t.accuracy_mean_pct:.2f} ± {t.accuracy_seed_sd_pp:.2f}",
                     f"{t.macro_f1_mean_pct:.2f} ± {t.macro_f1_seed_sd_pp:.2f}",f"{params:,}"])
    lines+=table(["模型","室内 %","室外 %","办公室 %","三位置准确率 %","Macro-F1 %","参数"],rows)
    rows=[]
    for (version,model),g in gains.groupby(["reference_version","reference_model"],sort=False):
        if version=="S50" and model not in (ARMS[0],MA):
            continue
        rows.append([version+" "+LABELS[model],f"{g.hstem_minus_reference_accuracy_pp.mean():+.3f}",
                     f"{g.hstem_minus_reference_accuracy_pp.std(ddof=1):.3f}",
                     "/".join(f"{v:+.3f}" for v in g.sort_values("seed").hstem_minus_reference_accuracy_pp),
                     f"{g.hstem_minus_reference_f1_pp.mean():+.3f}"])
    lines+=table(["A2-HStem 对照","平均准确率差 pp","差值 SD","5101/5102/5103 配对差 pp","平均 F1 差 pp"],rows)
    lines+=["新旧 HStem 比较同时包含增强策略与单视图改为双视图的训练预算变化。S51-B 采用四策略同等双视图预算，支持源域策略分析。S51-C 三个 Tokenizer 共用 A2、包顺序和增强随机流，内部结构差值可在这一训练条件下比较。Ma 原生表示、频带、增强和损失与三个 Tokenizer 不同，属于完整方法比较。","",
            "## 困难设备恢复与原有正确决策",""]
    tx_summary = recalls.groupby(["model","location","tx"])[["packets","correct"]].sum()
    old_summary = old_recall.groupby(["model","location","tx"])[["packets","correct"]].sum()
    def recall_value(table,model,site,tx):
        r = table.loc[model,site,tx]
        return 100*r.correct/r.packets
    lines+=table(["位置","TX","原 HStem 召回 %","A2-HStem 召回 %","本地 Ma 召回 %"],[
        [SITES[site],tx,f"{recall_value(old_summary,ARMS[0],site,tx):.2f}",
         f"{recall_value(tx_summary,ARMS[0],site,tx):.2f}",f"{recall_value(old_summary,MA,site,tx):.2f}"]
        for site in list(SITES)[:3] for tx in (1,2,7,9)])
    rows=[]
    for site in list(SITES)[:3]:
        g=flips[(flips.model==ARMS[0])&(flips.location==site)&(flips.tx.astype(str)=="all")]
        rows.append([SITES[site],int(g.old_correct.sum()),int(g.new_correct.sum()),
                     int(g.wrong_to_correct.sum()),int(g.correct_to_wrong.sum()),int(g.changed_prediction.sum())])
    lines+=["每位置为 400 个唯一包 × 三个种子，共 1,200 个决策。错误翻转使用相同包哈希和同一配对种子。所有设备均计入分母。",""]
    lines+=table(["位置","原正确 /1200","新正确 /1200","错转对","对转错","所有改判"],rows)
    htx = tx_summary.loc[ARMS[0]].copy()
    htx["recall"] = 100*htx.correct/htx.packets
    otx = old_summary.loc[ARMS[0]]
    htx["old_recall"] = 100*otx.correct/otx.packets
    changed = htx[htx.recall < htx.old_recall]
    lines+=table(["召回下降的位置","TX","原召回 %","A2 召回 %","差值 pp"],
                 [[SITES[site],tx,f"{r.old_recall:.2f}",f"{r.recall:.2f}",f"{r.recall-r.old_recall:+.2f}"]
                  for (site,tx),r in changed.iterrows()] or [["全部位置","—","—","—","0 个设备下降"]])
    packet_predictions = pd.read_csv(RESULTS/"S51_C_PREDICTIONS.csv")
    rows = []
    for model in ARMS[:3]:
        for tx in (1,7):
            g = packet_predictions[(packet_predictions.model==model)&(packet_predictions.location=="location3")&
                                   (packet_predictions.tx==tx)]
            wrong = g[g.correct==0].pred_tx.value_counts()
            rows.append([LABELS[model],tx,int(g.correct.sum()),f"TX{int(wrong.index[0])}" if len(wrong) else "—",
                         int(wrong.iloc[0]) if len(wrong) else 0])
    lines+=["办公室退化集中在 TX1 与 TX7。下表保留三个种子的全部 120 个决策。相同错误对在三个 A2 模型中都出现，严重程度随结构变化。",""]
    lines+=table(["办公室模型","TX","正确 /120","最常见错误类","落入该类次数"],rows)
    lines+=["完整的 270 个逐设备、逐位置、逐种子召回与 27 张混淆矩阵均随包交付。","",
            "## CFO 敏感性复测","",
            "复用 S51-A 的相同 400 个源验证包和每位置 400 包，八档非零 CFO 为 ±25、50、100、200 Hz。扫描在每个最终权重上直接进行，使用单次原模型推理。特征使用现有 64 维 pooled feature 归一化，与同一权重的干净特征比较。Margin 为真实类别 logit 减最高竞争类别 logit。每格均为三个种子等权均值。",""]
    outdoors = cfo[cfo.site=="location2"]
    lines+=table(["附加 CFO Hz","原 HStem %","A2-HStem %","原类别翻转 %","A2 类别翻转 %","原特征漂移","A2 特征漂移","原 margin","A2 margin"],[
        [int(hz),*(f"{r.loc[version,'accuracy_pct']:.2f}" for version in ("S50","S51-A2")),
         *(f"{r.loc[version,'flip_pct']:.2f}" for version in ("S50","S51-A2")),
         *(f"{r.loc[version,'mean_feature_drift']:.3f}" for version in ("S50","S51-A2")),
         *(f"{r.loc[version,'mean_margin']:.3f}" for version in ("S50","S51-A2"))]
        for hz,g in outdoors.groupby("hz") for r in [g.set_index("version")]])
    rob = robust.groupby(["version","site"]).mean(numeric_only=True)
    lines+=["平均掉分定义为干净准确率减八档扰动准确率的均值，保留有符号数值。±25 Hz 不对称取每个种子在两档的准确率差绝对值，再对种子平均。",""]
    lines+=table(["位置","版本","平均掉分 pp","平均类别翻转 %","各自干净正确包的错翻率 %","±25 Hz 不对称 pp"],[
        [SITES[site],version,f"{r.signed_mean_drop_pp:.2f}",f"{r.mean_prediction_flip_pct:.2f}",
         f"{r.mean_correct_to_error_pct:.2f}",f"{r.abs_plus25_minus_minus25_pp:.2f}"]
        for (version,site),r in rob.iterrows()])
    lines+=["每台设备每个 CFO 档位的召回、特征漂移、类间参考距离和 margin 全部保存在 S51_C_CFO_PER_TX.csv，用于核查改善覆盖的设备。类间参考来自各自权重在 4,000 个干净源包上的类中心。","",
            "## 模型选择、随机流与推理效率","",
            "全部 checkpoint 依据 400 个干净源验证包的 CE 最小值选择，精确相同时取较早轮。三模型每种子共享继承 S50 的非 Tokenizer 初始化、原始包顺序和逐 epoch 的分组件增强随机流。每个原始包生成两个独立增强视图，交叉熵平均。增强固定为 ±150 Hz CFO、全局均匀相位，50% 原 AWGN，50% 原 Ma Channel。参数与梯度检查覆盖三模型，合成双 epoch 恢复检查达到逐位相同。",""]
    lines+=table(["模型","种子","选中轮","源验证 CE","源验证准确率 %"],[
        [LABELS[j["arm"]],j["seed_label"],f["selected_epoch"],f"{f['validation_ce']:.5f}",
         f"{100*pd.read_csv(FINAL/j['id']/'history.csv').iloc[f['selected_epoch']-1].source_validation_accuracy:.2f}"]
        for j,f in zip(jobs,fits,strict=True)])
    lines+=["计时采用 RTX 4060 Laptop、FP32、关闭 TF32，输入已在 GPU 上。时间覆盖已对齐 IQ 到 logits，沿用 S50 的 12 次预热和 60 次串行测量。四模型在本轮训练结束后串行计时，Ma 使用 S50 封存权重。时间波动受硬件运行状态影响。",""]
    measures = cost.copy()
    measures["version"] = measures.model.map(lambda m: "S50 权重" if m==MA else "S51-A2")
    lines+=table(["版本/模型","Batch","p50 ms","p95 ms","包/s","峰值显存 MiB"],[
        [r.version+" "+LABELS[r.model],r.batch,f"{r.p50_ms:.3f}",f"{r.p95_ms:.3f}",
         f"{r.packets_per_second:.1f}",f"{r.torch_peak_allocated_mib:.1f}"] for r in measures.itertuples()])
    targets = [(site_value("S51-A2",ARMS[0],"location1"),95,"室内准确率 ≥95%"),
               (clean_out,90,"室外准确率 ≥90%"),
               (site_value("S51-A2",ARMS[0],"location3"),98,"办公室准确率 ≥98%"),
               (h.accuracy_mean_pct,94,"三位置准确率 ≥94%"),
               (h.macro_f1_mean_pct,92,"Macro-F1 ≥92%")]
    lines+=["## 研发目标与外部有效性",""]
    lines+=table(["预定目标","实际 %","完成"],[[label,f"{value:.2f}","是" if value>=threshold else "否"]
                                               for value,threshold,label in targets])
    lines+=["S50 的位置结果已用于失效分析和提出物理增强方向，S51-C 在这三个位置上的结果按开发实验报告。候选记录审计核对了 40 份距离子集的原始文件摘要与官方元数据。历史表格已包含四个距离的旧模型留出评价，因此这批数据具有历史暴露。Wired_DiffTx 和公开室外跨日记录仍需文件级身份、事件隔离和访问历史核验，才能登记后续确认。 "
            "[确认记录审计](S51_C_CONFIRMATION_AUDIT.zh-CN.md)","",
            "Ma Figure 10 的约 96.33% 为公开图形提取参考，本地 Ma 为 89.94%。完整方法比较使用本地相同固定包结果。原始 S49、S50 和 S51-A/B 结果均可追溯。"
            " [S50 原始报告](../../../s50_osu_ma/results/S50_RESULTS.zh-CN.md) · [S51-A/B 报告](../S51_AB_RESULTS.zh-CN.md)","",
            "[完整核验](S51_C_VERIFICATION.json) · [逐包预测](S51_C_PREDICTIONS.csv) · [配对差](S51_C_PAIRED_GAINS.csv) · "
            "[逐设备召回](S51_C_TX_PER_SEED.csv) · [CFO 汇总](S51_C_CFO_COMPARISON.csv)",""]
    (RESULTS/"S51_C_RESULTS.zh-CN.md").write_text("\n".join(lines),encoding="utf-8",newline="\n")


def archive():
    dest = Path("D:/crossatten/outputs/S51_C_RESULTS.zip")
    temp = dest.with_suffix(".tmp.zip")
    paths = {p:"research/s51_physics/"+p.relative_to(HERE).as_posix()
             for p in [*HERE.glob("*.py"),HERE/"README.md",*PUB.glob("*.json"),*PUB.glob("*.csv"),*PUB.glob("*.md"),*RESULTS.rglob("*")]
             if p.is_file()}
    for p in FINAL.rglob("*"):
        if p.is_file() and (p.name in ("model.pt","result.json","config.json","history.csv") or
                           p.parent==FINAL and p.suffix in (".json",".gz")):
            paths[p] = "execution/final/"+p.relative_to(FINAL).as_posix()
    for p in OUT.glob("S51_C_*.log"):
        paths[p] = "execution/"+p.name
    for p in (OUT/"confirmation_metadata").rglob("*.sigmf-meta"):
        paths[p] = "execution/confirmation_metadata/"+p.relative_to(OUT/"confirmation_metadata").as_posix()
    for folder in (BASE/"runs").iterdir():
        if folder.is_dir() and (folder/"result.json").exists():
            for name in ("model.pt","result.json","config.json","history.csv"):
                paths[folder/name] = "s50_sealed/"+folder.name+"/"+name
    paths[BASE/"runs/S50_CHECKPOINT_SEAL.json"] = "s50_sealed/S50_CHECKPOINT_SEAL.json"
    freeze = read_json(BUNDLE/"S50_PACKET_FREEZE.json")
    for name in ("S50_PACKET_FREEZE.json","S50_REGISTRATION.json",*freeze["audit_sha256"],
                 *(r["ledger"] for r in freeze["packet_arrays"].values())):
        paths[BUNDLE/name] = "s50_frozen/"+name
    for p in (HERE.parent/"s50_osu_ma/results").glob("*"):
        if p.is_file():
            paths[p] = "s50_reference/"+p.name
    hashes = {}
    with ZipFile(temp,"w",compression=ZIP_DEFLATED,compresslevel=3) as z:
        for path,name in paths.items():
            z.write(path,name)
            hashes[name] = sha(path)
        z.writestr("SHA256.json",json.dumps(hashes,indent=2)+"\n")
    with ZipFile(temp) as z:
        for name,digest in hashes.items():
            with z.open(name) as stream:
                if file_digest(stream,"sha256").hexdigest()!=digest:
                    raise ValueError(f"Archive member hash mismatch: {name}")
    temp.replace(dest)
    dest.with_suffix(".zip.sha256").write_text(sha(dest)+"  "+dest.name+"\n",encoding="ascii")
    print(dest,sha(dest),flush=True)


if __name__=="__main__":
    describe()
    archive()
