"""Build the complete S52 report and verify every archived member."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from hashlib import file_digest
import json
import shutil
import pandas as pd
from balance_common import *
from run_final import final_context

LABELS=dict(zip(ARMS,("HStem","CM-LP-FR","Long-Patch","Ma Spec+Siamese")))
SITENAMES=dict(zip(SITES,("室内","室外","办公室")))


def table(columns,rows):
    return ["| "+" | ".join(columns)+" |","|"+"|".join("---" for _ in columns)+"|",
            *["| "+" | ".join(map(str,row))+" |" for row in rows],""]


def report():
    root,jobs,fits,binding=final_context()
    selection=read_json(PUB/"S52_DECISION.json")
    check=read_json(PUB/"S52_VERIFICATION.json")
    source=pd.read_csv(PUB/"S52_SOURCE_FOLDS.csv")
    mean_source=source.groupby("strategy")[["clean_pct","stress_pct","worst_record_pct","q10_record_pct"]].mean()
    geometry=pd.read_csv(PUB/"S52_STAGE_GEOMETRY.csv")
    overlaps=pd.read_csv(PUB/"S52_CFO_OVERLAP.csv")
    margins=pd.read_csv(PUB/"S52_SOURCE_TX_MARGINS.csv")
    summary=pd.read_csv(PUB/"final/S52_SUMMARY.csv")
    site=pd.read_csv(PUB/"final/S52_SITE_SUMMARY.csv")
    selected=binding["strategy"]
    lines=["# S52 · 鲁棒性与设备判别性平衡研究","",
        f"本轮新增 **2 次 A4 源域筛选训练**，共 160 轮、5,600 次优化更新和 704,000 个网络输入视图。预先冻结的逐折规则选中 **{selected}**。"
        f"本轮新增完整训练 **{binding['new_fits']} 次**。"+("完整评价复用 S51-C 的九组 A2 封存权重。" if selected=="A2" else "三个 Tokenizer 各三个种子的完整训练均已完成。"),
        "",
        "A3 和 A4 在两个折上都改善了最差单条记录。第二折中，记录准确率第 10 百分位由 A2 的 83.19% 分别下降到 75.72% 和 80.20%，触发了候选资格中的尾部门槛。A4 保留为已经完成的源域研究结果。",
        "","## 训练前冻结的规则与新增视图","",
        "规则于 A4 正式训练前写入 S52_REGISTRATION.json。它在 S51 位置结果揭晓后提出，属于开发阶段的规则更新。每个折分别要求干净准确率和固定压力准确率各下降至多 1 pp、最差记录准确率至少增加 1 pp，以及第 10 百分位持平或改善。记录低分位采用各原始记录的干净准确率，按文件等权，线性插值分位数。入围策略先比较两折中较低的第 10 百分位，再比较平均最差记录准确率，精确相同时优先 A4，随后比较平均压力准确率。入围为空时回退 A2，并引用其已有九次相同配置训练。",
        "",
        "A4 的第一视图为原始 IQ 加 S50 AWGN 0–50 dB。第二视图逐位复用原 A2 双视图生成器的第二视图。实现先调用已有生成器，再以独立随机流的弱 AWGN 视图覆盖前半批。每批只有这两个视图输入共享模型，交叉熵平均。显式随机流、三模型配对及完整 epoch 恢复均已检查。"
        " [注册文件](S52_REGISTRATION.json) · [逐位视图检查与完整核验](S52_VERIFICATION.json)","",
        "## 两折源域筛选","",
        "两折、初始化、包清单、80 轮预算、优化器和七个固定压力条件完全继承 S51-B。A2/A3 使用原已封存结果，A4 为本轮新增训练。所有百分数均来自固定源域记录。",""]
    lines+=table(["策略","折","干净 %","压力 %","最差记录 %","记录 q10 %"],[
        [r.strategy,r.fold,*(f"{v:.2f}" for v in (r.clean_pct,r.stress_pct,r.worst_record_pct,r.q10_record_pct))]
        for r in source.itertuples()])
    lines+=table(["两折均值","干净 %","压力 %","最差记录 %","记录 q10 %"],[
        [s,*(f"{v:.2f}" for v in r)] for s,r in mean_source.iterrows()])
    lines+=["A4 第二折的最差记录由 6.00% 提升到 34.00%。该改善与其他较弱记录的下降同时存在。下表是该折 A4 相对 A2 下降最大的五个文件。",""]
    held=pd.read_csv(PUB/"S52_HELD_RECORDS.csv")
    sample=held[(held.fold==1)&(held.intervention=="clean")].pivot(index="record",columns="strategy",values="record_accuracy_pct")
    sample["delta"]=sample.A4-sample.A2
    lines+=table(["记录","A2 %","A3 %","A4 %","A4−A2 pp"],[
        [name,*(f"{v:.2f}" for v in (r.A2,r.A3,r.A4,r.delta))] for name,r in sample.sort_values("delta").head(5).iterrows()])
    lines+=["逐 TX margin 为原 logits 中真类减最大竞争类。每折十类的均值和第 10 百分位完整保存在 S52_SOURCE_TX_MARGINS.csv。Margin 会受到模型 logit 尺度影响，本轮选型使用准确率与文件级尾部指标。",
        "","## 频偏分布与增强重叠","",
        "下表使用原 S50 的 4,000 个训练包。原始频偏中位数间距来自物理估计。中心区间重叠为两段以各自中位数为中心、半宽 150 Hz 的区间交集长度除以 300 Hz。经验直方图重叠为两分布每档概率较小值之和。增强分布用每个训练包 64 个独立均匀漂移样本模拟，固定 NumPy 种子 52、每个设备对 100 档。模拟不增加正式训练。",""]
    lines+=table(["设备对","条件","中心间距 Hz","中心区间重叠 %","直方图重叠 %"],[
        [r.pair,r.condition,f"{r.raw_median_distance_hz:.2f}",
         "—" if r.condition=="raw" else f"{100*r.median_center_uniform_interval_overlap:.2f}",
         f"{100*r.histogram_overlap_coefficient:.2f}"] for r in overlaps.itertuples()])
    lines+=["增强确实扩大了这两组设备的 CFO 分布重叠。该计算没有单独控制信道、端到端学习和特征聚合，因此只能支持判别信息与鲁棒性存在权衡的假设。",
        "","## 分层特征诊断","",
        f"源侧取 TX1、TX3、TX6、TX7 每份原始记录最多三个均匀间隔包，共 {len(pd.read_csv(PUB/'S52_DIAGNOSTIC_SOURCE_PACKETS.csv'))} 包。"
        "办公室使用对应四台 TX 的全部 160 包。S50 与 S51-C 各三个 Tokenizer、各三个种子，共十八组封存权重。"
        "原生中间张量展平后按包做单位范数归一化，计算设备对中心距离平方除以两类类内散布均值。"
        "该分离比在各自学习的特征空间内描述。HStem 记录四级输出，FR/LP 记录实际单次长投影，三者共同记录 Shared CNN、两层 MHA 和 64 维 pooled feature。",
        "",
        "下表为 HStem 干净条件下三个种子的分离比均值。",""]
    clean=geometry[(geometry.model==ARMS[0])&(geometry.condition=="clean")]
    grouped=clean.groupby(["population","pair","stage","version"]).separation_ratio.mean()
    lines+=table(["数据","设备对","层","原 HStem","A2-HStem"],[
        [population,pair,stage,f"{grouped.loc[population,pair,stage,'S50']:.3f}",
         f"{grouped.loc[population,pair,stage,'S51_A2']:.3f}"]
        for population in ("source","office") for pair in ("TX1_TX3","TX6_TX7")
        for stage in ("Shared_CNN","HStem_stage1","HStem_stage2","HStem_stage3","HStem_stage4","MHA1","MHA2","Pooled64")])
    lines+=["源域 pooled 分离比在 A2 下更高，办公室对应设备对的分离比更低。HStem 在源域的末级 Tokenizer 输出分离比降低，而 MHA 与 pooled 输出又提高，显示各阶段表现具有输入条件依赖。所有层均来自端到端训练后的不同权重，这些观测无法把实际误判的因果责任分配到某一层。",
        "",
        "共享 CNN、四级 HStem 或实际长投影、两层 MHA 与 pooled 的全部指标包含类内散布、逐记录中心散布及同包干预前后的归一化特征漂移。干预为 ±25、±150 Hz、90° 相位及原 Ma 随机信道。逐包真类 margin 与指定竞争类 margin 在 S52_PAIR_MARGINS.csv。",
        "",
        "下表是 pooled feature 在办公室的三种子分离比。",""]
    pooled=geometry[(geometry.population=="office")&(geometry.condition=="clean")&(geometry.stage=="Pooled64")]
    pool=pooled.groupby(["model","pair","version"]).separation_ratio.mean()
    lines+=table(["模型","设备对","S50","S51 A2"],[
        [LABELS[a],p,f"{pool.loc[a,p,'S50']:.3f}",f"{pool.loc[a,p,'S51_A2']:.3f}"]
        for a in ARMS[:3] for p in ("TX1_TX3","TX6_TX7")])
    lines+=["## 新旧权重的错误互补","",
        "以下为相同办公室包、相同种子的描述性对照。真标签仅用于统计错误。所有结果使用各自单模型的原始推理路径。",""]
    comp=pd.read_csv(PUB/"S52_OFFICE_COMPLEMENTARITY.csv").groupby(["model","tx"]).sum(numeric_only=True)
    lines+=table(["模型","TX","原模型独对","A2 独对","共同正确","共同错误"],[
        [LABELS[a],tx,*(int(r[k]) for k in ("only_original_correct","only_a2_correct","both_correct","both_wrong"))]
        for (a,tx),r in comp.iterrows()])
    lines+=["互补统计显示办公室 TX1 与 TX7 的原模型正确决策大多在 A2 下丢失。该互补性属于事后标签分析。",
        "","## 最终策略与冻结结果复核","",
        f"最终策略为 {selected}。当前分支新增完整训练 {binding['new_fits']} 次、更新 {binding['new_updates']:,} 次。"
        "A2 回退分支复核原 S51-C 九组封存权重，并逐包验证预测与原结果完全相同。"
        "本轮 A4 的三个目标位置评价数为 0。",""]
    version="S52_"+selected
    def site_accuracy(model,location):
        return site[(site.version==version)&(site.model==model)&(site.location==location)].iloc[0].accuracy_pct
    latest=summary[summary.version==version]
    lines+=table(["模型","室内 %","室外 %","办公室 %","三位置 % ± 种子 SD","Macro-F1 %"],[
        [LABELS[r.model],*(f"{site_accuracy(r.model,s):.2f}" for s in SITES),
         f"{r.accuracy_pct_mean:.2f} ± {r.accuracy_pct_std:.2f}",f"{r.macro_f1_pct_mean:.2f}"]
        for r in latest.itertuples()])
    costs=pd.read_csv(PUB/"final/S52_INFERENCE.csv")
    lines+=["效率在所有训练与诊断结束后串行复测。RTX 4060 Laptop、FP32、TF32 关闭，GPU 驻留的已对齐 8192 点 IQ 到 logits，12 次预热、60 次测量。Ma 使用原 S50 权重。",""]
    lines+=table(["模型","Batch","p50 ms","p95 ms","包/s","峰值 MiB"],[
        [LABELS[r.model],r.batch,f"{r.p50_ms:.3f}",f"{r.p95_ms:.3f}",f"{r.packets_per_second:.1f}",
         f"{r.torch_peak_allocated_mib:.1f}"] for r in costs.itertuples()])
    lines+=["九组权重的逐位置、逐设备准确率及 Macro-F1、27 张混淆矩阵、10,800 个逐包预测，以及 43,200 个 CFO 扫描逐包决策均已复核。三个位置已用于方法开发，整体结果按开发实验报告。",
        "","## 论文与跨接收机适用范围","",
        "本轮策略筛选回退 A2，新增 Shen 正式训练为 0。OSU 与 Shen 的当前代码使用相同 8192 点 IQ 输入及原模型推理入口，训练策略的输入接口兼容性可以由代码核对。"
        "物理漂移范围、类间 CFO 间距、会话结构和源域分布会影响增强后的判别性，跨接收机有效性仍需相应的源域协议验证。"
        "本轮对先前明确保护的六台 Shen 接收机的数据读取数为 0。",
        "",
        "独立确认记录审计见 S51-C。距离子集已有历史留出评价，室外跨日候选的对应 SigMF 请求返回 404，后续身份与访问史仍需核实。 "
        "[既有审计](../../s51_physics/results/final/S51_C_CONFIRMATION_AUDIT.zh-CN.md)",
        "",
        "[注册与规则](S52_REGISTRATION.json) · [源域决定](S52_DECISION.json) · [完整核验](S52_VERIFICATION.json) · "
        "[全部分层指标](S52_STAGE_GEOMETRY.csv) · [逐记录数据](S52_HELD_RECORDS.csv)",""]
    (PUB/"S52_REPORT.zh-CN.md").write_text("\n".join(lines),encoding="utf-8",newline="\n")


def archive():
    root,jobs,fits,binding=final_context()
    dest=Path("D:/crossatten/outputs/S52_BALANCE_RESULTS.zip")
    temp=dest.with_suffix(".tmp.zip")
    paths={p:"research/s52_balance/"+p.relative_to(HERE).as_posix()
           for p in [*HERE.glob("*.py"),HERE/"README.md",*PUB.rglob("*")] if p.is_file()}
    for p in OUT.rglob("*"):
        if p.is_file() and (p.name in ("model.pt","result.json","config.json","history.csv") or p.suffix in (".log",".gz")):
            paths[p]="execution/"+p.relative_to(OUT).as_posix()
    for strategy in ("A2","A3"):
        for fold in (0,1):
            folder=PREVIOUS/"screen"/f"{strategy}_fold{fold}"
            for name in ("model.pt","seal.json","history.csv","held_records.csv"):
                paths[folder/name]=f"s51_screen/{folder.name}/{name}"
    for directory,prefix in ((BASE/"runs","s50_weights"),(PREVIOUS/"final","s51_a2_weights")):
        for folder in directory.iterdir():
            if folder.is_dir() and (folder/"result.json").exists():
                for name in ("model.pt","result.json","config.json","history.csv"):
                    paths[folder/name]=f"{prefix}/{folder.name}/{name}"
    for p in (PREVIOUS_PUB/"S51_SOURCE_FOLDS.csv",PREVIOUS_PUB/"S51_B_REGISTRATION.json",
              PREVIOUS_PUB/"S51_B_FOLDS.csv",PREVIOUS/"final/S51_C_CHECKPOINT_SEAL.json",
              BASE/"runs/S50_CHECKPOINT_SEAL.json",BUNDLE/"S50_REGISTRATION.json",BUNDLE/"S50_PACKET_FREEZE.json"):
        paths[p]="references/"+p.name
    for p in (ROOT/"research/s51_physics").glob("*.py"):
        paths[p]="research/s51_physics/"+p.name
    for name in ("S50_TRAIN_PACKETS.csv","S50_VALIDATION_PACKETS.csv","S50_LOCATION1_PACKETS.csv",
                 "S50_LOCATION2_PACKETS.csv","S50_LOCATION3_PACKETS.csv","S50_RECORDS.csv"):
        paths[BUNDLE/name]="references/"+name
    hashes={}
    with ZipFile(temp,"w",compression=ZIP_DEFLATED,compresslevel=3) as z:
        for p,name in paths.items():
            z.write(p,name)
            hashes[name]=sha(p)
        z.writestr("SHA256.json",json.dumps(hashes,indent=2)+"\n")
    with ZipFile(temp) as z:
        for name,digest in hashes.items():
            with z.open(name) as f:
                if file_digest(f,"sha256").hexdigest()!=digest:
                    raise ValueError("Archive hash mismatch: "+name)
    temp.replace(dest)
    digest=sha(dest)
    dest.with_suffix(".zip.sha256").write_text(digest+"  "+dest.name+"\n",encoding="ascii")
    print(dest,digest,flush=True)


if __name__=="__main__":
    report()
    archive()
