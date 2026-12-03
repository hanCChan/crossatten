"""Produce the staged S51-A/B report and a portable, verified artifact bundle."""
import json
from zipfile import ZipFile, ZIP_DEFLATED
import pandas as pd

from physical import ARMS, HERE, MA
from cohort import BASE, BUNDLE, OUT, PUB, SITES
from run_experiment import read_json, sha, write_json

NAMES=dict(zip(ARMS,("HStem","CM-LP-FR","Long-Patch","Ma")))
SITE_NAMES=dict(zip(("validation",*SITES),("原源验证","室内","室外","办公室")))
FAMILIES=("clean","cfo","phase","timing","multipath","channel","common_125k")
HEADER=["条件","干净","CFO 扫描","全局相位","半采样定时","固定双径","Ma 信道含噪","共同带宽"]


def table(header,rows):
    return ["| "+" | ".join(header)+" |","|"+"|".join("---" for _ in header)+"|",
            *["| "+" | ".join(map(str,r))+" |" for r in rows],""]


def family(s):
    for k in ("cfo","phase","timing"):
        if s.startswith(k+"_"):
            return k
    return s


def freeze_selected_recipe():
    decision=read_json(PUB/"S51_B_DECISION.json")
    source=read_json(PUB/"S51_B_REGISTRATION.json")
    s50=read_json(BUNDLE/"S50_REGISTRATION.json")
    jobs=[j for j in s50["jobs"] if j["arm"]!=MA]
    recipe=dict(status="SOURCE_SELECTED",decision_sha256=sha(PUB/"S51_B_DECISION.json"),
                screening_registration_sha256=sha(PUB/"S51_B_REGISTRATION.json"),
                s50_registration_sha256=sha(BUNDLE/"S50_REGISTRATION.json"),
                packet_freeze_sha256=s50["cohort_sha256"],selected=decision["selected"],
                additional_cfo_bound_hz=decision["full_source_bound_hz"] if decision["selected"]!="A0" else 0,
                views_per_original=2,training_augmentation_code_sha256=source["code_sha256"]["physical.py"],
                ce="average CE of both views",consistency=source["fit"]["pc"] if decision["selected"]=="A3" else "disabled",
                inference="original single raw IQ forward, no test-time CFO adjustment or oracle",
                fit_protocol="S50 source train and source validation; S50 AdamW and 5-epoch warmup/cosine; earliest minimum clean source CE",
                target_protocol="one unified S50 evaluation after nine fits sealed; three locations are exploratory",
                reference="S50 sealed local Ma, no refit",jobs=jobs,updates=sum(j["update_limit"] for j in jobs))
    write_json(PUB/"S51_SELECTED_RECIPE.json",recipe)


def report():
    a=pd.read_csv(PUB/"S51_A_PER_SEED.csv")
    a["family"]=a.intervention.map(family)
    group=a.groupby(["model","site","family"])[["accuracy_pct","mean_feature_drift","mean_source_separation",
                                              "drift_exceeds_separation_pct","margin_change"]].mean()
    group.to_csv(PUB/"S51_A_FAMILY_SUMMARY.csv",lineterminator="\n")
    b=pd.read_csv(PUB/"S51_B_FOLDS.csv")
    means=b.groupby("strategy")[["clean_pct","stress_pct","worst_record_pct"]].mean()
    decision=read_json(PUB/"S51_B_DECISION.json")
    sel=decision["selected"]
    ver=read_json(PUB/"S51_AB_VERIFICATION.json")
    identity=pd.read_csv(PUB/"S51_RECORD_IDENTITY.csv")
    focus=pd.read_csv(PUB/"S51_FOCUS_ERRORS.csv")
    energy=pd.read_csv(PUB/"S51_SPECTRAL_ENERGY.csv")
    g=group.loc[ARMS[0],"location2"]
    biggest=min(("cfo","phase","timing","multipath","channel"),key=lambda c:g.loc[c,"accuracy_pct"])
    labels=dict(zip(FAMILIES,HEADER[1:]))
    desc={"A0":"AWGN + CE","A1":"AWGN、CFO、相位 + CE","A2":"A1 加混合信道分支 + CE","A3":"A2 加同包特征一致性"}
    lines=["# S51-A/B · HStem 物理扰动诊断与源域训练筛选","",
           f"12 组 S50 权重完成 18 个条件的同包干预。8 组源域训练全部完成，共 {ver['source_screen']['actual_updates']:,} 次更新。预先冻结的选择规则选出 **{sel}（{desc[sel]}）**。训练选择只使用 OSU 室内五天记录。",
           "",f"原 S50 HStem 的室外准确率为 {g.loc['clean','accuracy_pct']:.2f}%。五类物理改变中，室外平均准确率最低的是{labels[biggest]}（{g.loc[biggest,'accuracy_pct']:.2f}%）。这些干预直接量化模型敏感性。真实室外采集同时包含设备、传播与记录差异，单项干预不能给出这批错误的唯一物理成因。",
           "","## 记录隔离的策略比较","",
           "两折验证日期分别为 2021-05-29、06-01，以及 2021-05-30、05-31、06-02。两侧的日期、原始文件 SHA-256 与包哈希互斥，十类齐全。两折交替留出 2,057 和 2,343 包。每项策略每折训练 80 轮，batch 64 个原始包，各做两个独立增强视图。四策略在同一折共享初始化、批次顺序与原始包。A0 也执行双视图，因此是 S51 的训练预算对照。",
           "","源域干净和压力指标均为十类等权准确率，百分数。压力列先对七个冻结干预等权，再对两折等权。最差记录列先取各折干净条件下最低的单文件准确率，再平均。折数为二，以下差异用于研发筛选。",""]
    lines+=table(["策略","干净 %","压力 %","最差记录 %","相邻策略压力差 pp"],[
        [a0,*(f"{v:.2f}" for v in means.loc[a0]),"—" if i==0 else f"{means.loc[a0,'stress_pct']-means.iloc[i-1].stress_pct:+.2f}"]
        for i,a0 in enumerate(means.index)])
    lines+=[f"入选条件为相较 A0 干净下降至多 1 pp、压力至少增加 1 pp、最差记录均值持平或改善。入围集合为 {', '.join(decision['eligible']) or '空集'}。入围策略中选择距最佳压力均值 1 pp 内最简单的一项，入围为空时选择 A0。A1 同时改变 CFO 和相位；A2 的信道分支自带 10–40 dB 噪声，A2−A1 合并反映多径、衰落和该分支噪声条件的变化。A3−A2 单独改变一致性项。",""]
    gap=means.loc["A3"]-means.loc["A2"]
    lines+=[f"A3 相对 A2 在干净和压力条件下分别提高 {gap.clean_pct:.2f} 和 {gap.stress_pct:.2f} pp，最差记录均值提高 {gap.worst_record_pct:.2f} pp。后者在两个验证折方向一致。登记规则优先考虑平均压力表现与策略复杂度，最差记录只设相对 A0 的门槛。这解释了 A3 的尾部改善与 A2 的最终入选可以同时成立。",""]
    lines+=table(["策略","折","最佳轮","更新","干净 %","压力 %","最低记录 %"],[
        [r.strategy,r.fold,r.best_epoch,r.updates,f"{r.clean_pct:.2f}",f"{r.stress_pct:.2f}",f"{r.worst_record_pct:.2f}"] for r in b.itertuples()])
    lines+=["优化器继承 S50 AdamW 和五轮 warmup/cosine。每个折按干净验证的 TX 等权 CE 取最小值。训练侧同 TX 跨日 CFO 中位数绝对差的第 90 百分位为 100.34 和 71.71 Hz，两折均使用 ±150 Hz；全源对应值为 78.91 Hz。A2/A3 每个视图以 0.5 概率走原 Ma 五径信道及其 AWGN，其余走 0–50 dB AWGN。A3 的余弦项于第 6–15 轮线性增加至 0.1。验证压力为 ±100 Hz、±90°、±0.5 点及独立随机信道。每个策略所见的验证扰动实现相同。",
           "","## 封存权重的反事实结果","",
           "下面均为准确率百分数。CFO 列对 ±25、50、100、200 Hz 八档等权，相位列对 −90°、45°、90°、180° 等权，定时列对 ±0.5 点等权。每类实验对三个种子等权。各档难度和物理量不同。固定双径是直达加一个延迟两点、相对系数 0.65j 的回波。Ma 信道使用五个分数延迟支路及独立噪声。定时插值读取原记录真实两侧上下文。",""]
    lines+=table(HEADER,[[NAMES[arm]+" · 室外",*(f"{group.loc[(arm,'location2',k),'accuracy_pct']:.2f}" for k in FAMILIES)] for arm in ARMS])
    lines+=table(HEADER,[["HStem · "+SITE_NAMES[site],*(f"{group.loc[(ARMS[0],site,k),'accuracy_pct']:.2f}" for k in FAMILIES)] for site in ("validation","location1","location3")])
    h=a[(a.model==ARMS[0])&(a.site=="location2")]
    lines+=["### 有符号 CFO 扰动与室外错误翻转","",
            "同一幅度的正负频移可产生相反效果。原封存权重在 +25 Hz 时恢复 316 个错误决策，同时破坏 41 个正确决策。TX1 和 TX7 的恢复幅度与 TX9 不同。四档相位旋转和两个半采样定时干预均未引起室外类别翻转，因此这组结果不足以触发绝对相位前端替换。目标上的最佳频移不用于训练、测试校准或部署。",""]
    by_cfo=[]
    for hz in (-200,-100,-50,-25,0,25,50,100,200):
        kind=f"cfo_{hz}" if hz else "clean"
        v=h[h.intervention==kind]
        sub=focus[(focus.model==ARMS[0])&(focus.site=="location2")&(focus.intervention==kind)]
        by_cfo.append([f"{hz:+d}",f"{v.accuracy_pct.mean():.2f}",int(v.recovered.sum()),int(v.new_errors.sum()),
                       *(f"{100*sub[sub.tx==tx].correct.sum()/sub[sub.tx==tx].n.sum():.2f}" for tx in (1,2,7,9))])
    lines+=table(["附加 Hz","准确率 %","错转对","对转错","TX1 召回 %","TX2","TX7","TX9"],by_cfo)
    lines+=["在各模型自身特征空间内，单位归一化的 pooled feature 按欧氏距离计算漂移。类间参考为同 TX 的干净源训练中心到最近其他 TX 中心的距离。前三个模型使用原 64 维池化表示，Ma 使用原生 256 维表示。Margin 为真类 logit 减最大竞争类 logit。跨模型 logit 的量纲与校准不同。",""]
    lines+=table(["HStem 室外干预","平均 margin 变化","平均特征漂移","最近异类中心间距均值","漂移超过间距 %"],[
        [labels[k],*(f"{g.loc[k,col]:.3f}" for col in ("margin_change","mean_feature_drift","mean_source_separation")),f"{g.loc[k,'drift_exceeds_separation_pct']:.2f}"] for k in FAMILIES])
    lines+=["每个位置每台 TX 有 40 个独立包。下表各格合并三种子的 120 个决策。箭头右侧为事先指定的混淆类别。完整的逐包与逐 TX 表保留所有变化，包括加扰后改判正确和原本正确后出错。",""]
    pairs=[]
    for tx,c in ((1,3),(2,4),(7,6),(9,10)):
        for site in (("location1","location2") if tx==9 else ("location2",)):
            z=focus[(focus.site==site)&(focus.tx==tx)&(focus.intervention=="clean")]
            vals=[]
            for arm in (ARMS[0],MA):
                gg=z[z.model==arm]
                vals.append(f"{100*gg.correct.sum()/gg.n.sum():.2f}")
            pairs.append([SITE_NAMES[site],f"TX{tx} → TX{c}",*vals,int(z[z.model==ARMS[0]].to_confuser.sum())])
    lines+=table(["位置","预指定错误对","HStem 召回 %","Ma 召回 %","HStem 落入该错误类 / 120"],pairs)
    med=pd.read_csv(BUNDLE/"S50_TRAIN_PACKETS.csv").groupby("tx").cfo_hz.median()
    outside=pd.read_csv(BUNDLE/"S50_LOCATION2_PACKETS.csv").groupby("tx").cfo_hz.median()
    lines+=["室外 TX1、TX2、TX7、TX9 的包频偏中位数均向负方向移动。TX9 与其错误类别 TX10 在源训练侧相距约 879 Hz，室外漂移量约 −101 Hz。简单按两个设备的源 CFO 中心距离不足以解释 TX9→TX10。下表仅在诊断阶段按真实标签统计。",""]
    lines+=table(["室外设备","源本类 CFO 中位数 Hz","室外本类中位数 Hz","跨位置差 Hz","混淆类源中位数 Hz"],[
        [f"TX{t} → TX{p}",f"{med[t]:.2f}",f"{outside[t]:.2f}",f"{outside[t]-med[t]:+.2f}",f"{med[p]:.2f}"]
        for t,p in ((1,3),(2,4),(7,6),(9,10))])
    lines+=["## TX9 身份与可访问信号频带","",
            "保留的 TX9 记录标注 Device9、LoPy4，原始文件与 SigMF 摘要均可追溯。公开清单缺少设备序列号。Day4 Device8 与 Device9 的 IQ_2 字节完全相同，两份均已在 S50 排除。本轮核验所有使用中的原始文件与该排除清单无交集。Day2 没有合格的 TX9 源包。跨日 CFO 可反映变化，也可能同时受到收发本振和采集条件影响。",""]
    nine=identity[identity.tx==9]
    lines+=table(["条件","日期","文件数","包数","各文件/角色 CFO 中位数范围 Hz"],[
        [role,date,v.record.nunique(),int(v.packets.sum()),f"{v.median_cfo_hz.min():.1f} 至 {v.median_cfo_hz.max():.1f}"]
        for (role,date),v in nine.groupby(["role","date"])])
    lines+=["TrueIB 实施 |f|≤62.5 kHz。Ma 原生 STFT 保留 52/128 个频率点，bin 间隔 7.8125 kHz，名义总宽度 406.25 kHz。下表是原始 IQ 完整窗口 FFT 能量分数的逐包均值；Ma 的矩形短窗存在谱泄漏，名义频带能量只作频谱描述。共同带宽列先在测试时对原始 IQ 限至 125 kHz，再用同一组权重推理。Ma 的输入分布因此发生变化，性能差不能分解为某个频带的独立训练收益。",""]
    lines+=table(["位置","TrueIB 内 %","Ma 名义额外频带 %","其余 %","Ma 原生准确率 %","Ma 限带准确率 %"],[
        [SITE_NAMES[site],*(f"{100*energy[energy.role==site][k].mean():.2f}" for k in ("true_ib_fraction","ma_nominal_extra_fraction","outside_both_fraction")),
         f"{group.loc[(MA,site,'clean'),'accuracy_pct']:.2f}",f"{group.loc[(MA,site,'common_125k'),'accuracy_pct']:.2f}"] for site in SITES])
    lines+=["## 推理成本与交付范围","",
            "实测对象为源筛选选中策略的折 0 HStem 权重。输入为 GPU 上已对齐的 8192 点 IQ，RTX 4060 Laptop、FP32、关闭 TF32，测量一次原模型前向，使用 S50 的预热及计时函数。峰值显存包含模型、张量与计时过程，训练的双视图和一致性计算均在推理路径外。",""]
    timing=pd.read_csv(PUB/"S51_B_INFERENCE.csv")
    lines+=table(["batch","参数","p50 ms","p95 ms","包/s","峰值 MiB"],[[r.batch,133690,f"{r.p50_ms:.3f}",f"{r.p95_ms:.3f}",f"{r.packets_per_second:.1f}",f"{r.torch_peak_allocated_mib:.1f}"] for r in timing.itertuples()])
    lines+=["S51-B 的源域结果用于冻结训练策略。S50 HStem 84.19%、本地 Ma 89.94%、Ma 图 10 约 96.33% 是不同来源的参照。三个 S50 位置已用于提出研发方向，后续在它们上的统一评价属于开发比较。独立确认需要可追溯的未参与方法选择的采集记录或接收机。","","[源域登记](S51_B_REGISTRATION.json) · [源域决定](S51_B_DECISION.json) · [干预逐种子](S51_A_PER_SEED.csv) · [干预逐设备](S51_A_PER_TX.csv) · [错误对](S51_FOCUS_ERRORS.csv) · [核验记录](S51_AB_VERIFICATION.json)",""]
    lines+=["[冻结的最终训练策略](S51_SELECTED_RECIPE.json) 给出九组拟合对应的 S50 原始训练与验证清单、模型及配对种子、双视图和损失、既有 Ma 对照与统一评价规则。该文件不包含新模型的目标成绩。既往 S45 已记录 OSU 跨日、配置、位置和双 RX 的历史评价。距离子集仍需补齐文件级身份与暴露审计，Wired_DiffTx 是 S49 留档的备选。当前没有经过完整核验的盲测成绩。 [S45 历史审计](../../s45_data_protocol/S45_DATA_PROTOCOL_AUDIT.zh-CN.md) · [S49 协议](../../s49_osu_outdoor/S49_PROTOCOL.zh-CN.md)",""]
    (PUB/"S51_AB_RESULTS.zh-CN.md").write_text("\n".join(lines),encoding="utf-8",newline="\n")


def archive():
    dest=OUT.parent/"outputs"/"S51_AB_RESULTS.zip"
    tmp=dest.with_suffix(".tmp.zip")
    files={p:"research/s51_physics/"+p.relative_to(HERE).as_posix() for p in [*HERE.glob("*.py"),HERE/"README.md",*PUB.glob("*")] if p.is_file()}
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and (p.name in {"S51_A.log","S51_A.err.log","S51_B.log","S51_B.err.log"} or p.name.endswith("_interventions.csv.gz") or
                            p.parent.parent==OUT/"screen" and p.name in {"history.csv","seal.json","model.pt","held_records.csv"}):
            files[p]="execution/"+p.relative_to(OUT).as_posix()
    for job in read_json(BASE/"runs/S50_CHECKPOINT_SEAL.json")["fits"]:
        name=job["job"]["id"]
        p=BASE/"runs"/name/"model.pt"
        files[p]=f"s50_sealed/{name}/model.pt"
    files[BASE/"runs/S50_CHECKPOINT_SEAL.json"]="s50_sealed/S50_CHECKPOINT_SEAL.json"
    packet_freeze=read_json(BUNDLE/"S50_PACKET_FREEZE.json")
    for name in ("S50_PACKET_FREEZE.json","S50_REGISTRATION.json",*packet_freeze["audit_sha256"],
                 *(r["ledger"] for r in packet_freeze["packet_arrays"].values())):
        files[BUNDLE/name]="s50_frozen/"+name
    with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=3) as z:
        hashes={}
        for p,n in files.items():
            z.write(p,n)
            hashes[n]=sha(p)
        z.writestr("SHA256.json",json.dumps(hashes,indent=2)+"\n")
    from hashlib import file_digest
    with ZipFile(tmp) as z:
        for n,digest in hashes.items():
            with z.open(n) as f:
                if file_digest(f,"sha256").hexdigest()!=digest:
                    raise ValueError(n)
    tmp.replace(dest)
    dest.with_suffix(".zip.sha256").write_text(sha(dest)+"  "+dest.name+"\n",encoding="ascii")
    print(dest,sha(dest),flush=True)


if __name__=="__main__":
    freeze_selected_recipe()
    report()
    archive()

