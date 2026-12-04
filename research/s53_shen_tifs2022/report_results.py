"""Build an auditable S53 result report and package every retained fit."""
from active_protocol import *
from zipfile import ZipFile,ZIP_DEFLATED
import pandas as pd
import importlib.metadata
import platform
import subprocess
import argparse

ANALYSIS=HERE/"analysis"
RESULTS=HERE/"results"
LABELS={"HStem-MHA":"HStem","CM-LP-FR-MHA":"CM-LP-FR","Long-Patch-MHA":"Long-Patch",
        "Ma-Spec-Siamese":"Ma Spec+Siamese","Shen-CIS-CE":"Shen-CIS-CE","FAN-stage1":"FAN",
        "IB-RFF-stage2":"IB-RFF","WaveMLP-adapted":"WaveMLP-adapted"}


def table(columns,rows):
    return ["","| "+" | ".join(columns)+" |","| "+" | ".join("---" for _ in columns)+" |",
        *["| "+" | ".join(map(str,row))+" |" for row in rows],""]


def report():
    plan=active_seal()
    verified=json.loads((ANALYSIS/"S53_VERIFICATION.json").read_text(encoding="utf-8"))
    assert verified["prediction_instances"]==480000
    post=json.loads((ANALYSIS/"S53_POSTCHECK_SEAL.json").read_text(encoding="utf-8"))
    for name,expected in post["files_sha256"].items():
        assert digest(ANALYSIS/name)==expected,name
    summary=pd.read_csv(RESULTS/"S53_SUMMARY.csv").set_index(["method","group"])
    group=pd.read_csv(RESULTS/"S53_GROUP_METRICS.csv")
    seeds=group[group.group=="all"].pivot(index="method",columns="seed",values="accuracy_pct")
    scene=pd.read_csv(RESULTS/"S53_SCENE_METRICS.csv").pivot_table(index="scenario",columns="method",values="accuracy_pct").reindex(["D"+str(k) for k in range(1,11)])
    convergence=pd.read_csv(ANALYSIS/"S53_SOURCE_CONVERGENCE.csv")
    costs=pd.read_csv(ANALYSIS/"S53_INFERENCE.csv")
    cf=pd.read_csv(ANALYSIS/"S53_CFO_SWEEP.csv")
    clean=cf[cf.additional_cfo_hz==0].groupby("method").accuracy_pct.mean()
    sweep=cf[cf.additional_cfo_hz!=0].groupby("method")[["accuracy_pct","decision_flip_pct","clean_correct_error_flip_pct"]].mean()
    macs=json.loads((ANALYSIS/"S53_TOKENIZER_MACS.json").read_text(encoding="utf-8"))
    lines=["# S53 正式实验结果与核验报告","",
        "**八方法、三个种子的24个训练阶段全部完成并封存；十场景统一评价于2026-12-04 19:42:13（北京时间）结束。ASKNet按作者范围修订排除。**","",
        "HStem十场景平均准确率为92.105%，种子样本标准差8.565 pp；相对计算匹配CM-LP-FR平均增加4.558 pp。HStem有两个种子超过96%，另一个为82.220%；配对并非全部领先。外部基线存在明显的源域训练失败，因此本轮不支持‘稳定显著击败所有强基线’的说法。","",
        "## 完成范围与完整性","",
        f"实际完成{verified['models']}个训练阶段、{verified['epochs']}个epoch、{verified['optimizer_updates']:,}次优化更新；上限294,540次。24组权重、240份目标logits/预测、480,000次判决已逐份核验。混淆矩阵、场景准确率、Macro-F1、分组均值和三种子样本标准差均独立复算一致。","",
        "11份原始HDF5共24,000个唯一float32输入包，无源／目标重复包。所有方法使用3,600训练包、400源验证包、每场景2,000目标测试包。TX31–40映射为标签0–9。由于没有记录／会话标识，只能声明包级源训练／验证隔离。单台N210的十场景结果是信道泛化评价，不能计为十台独立接收机。","",
        "原始27阶段登记、作者排除ASKNet的范围修订，以及两次断点续跑均保留。恢复后没有补种子、重选数据或增加训练。2026-12-04 13:04启动，19:42完成；中间存在中断，日历耗时不能当作纯GPU训练时间。","",
        "## 所有种子与整体结果","",
        "单位为%；均值和样本SD基于三个固定种子的十场景等权均值，n=3。SD描述优化波动，不是独立物理RX的置信区间。"]
    lines+=table(["方法","5101","5102","5103","均值±SD","Macro-F1均值"],[
        [LABELS[m],*(f"{seeds.loc[m,s]:.3f}" for s in (5101,5102,5103)),
         f"{summary.loc[(m,'all'),'accuracy_pct_mean']:.3f} ± {summary.loc[(m,'all'),'accuracy_pct_sd']:.3f}",
         f"{summary.loc[(m,'all'),'macro_f1_pct_mean']:.3f}"] for m in plan["active_methods"]])
    lines+=["## 内部受控比较","",
        "HStem、FR和Long-Patch共同使用A2、同一后端、数据、种子、共享参数初始化和优化预算；三者每个种子均完成200轮。外部方法保留各自输入、增强与训练目标，属于完整方法比较。"]
    lines+=table(["种子","HStem","FR","HStem−FR（pp）"],[
        [s,f"{seeds.loc['HStem-MHA',s]:.3f}",f"{seeds.loc['CM-LP-FR-MHA',s]:.3f}",
         f"{seeds.loc['HStem-MHA',s]-seeds.loc['CM-LP-FR-MHA',s]:+.3f}"] for s in (5101,5102,5103)])
    lines+=["平均增益+4.558 pp，2/3个种子为正；seed5101反而低13.245 pp。十个场景在三种子取均值后HStem全部高于FR，但这些场景共享模型和接收机，不能把它们当作十个独立接收机重复来夸大显著性。","",
        "Long-Patch平均30.407%，但源验证仅10.5%、38.25%、48.5%，说明差距包含学习／优化未充分成功，不能全部归因于跨域表示机制。HStem seed5101的干净源训练85.389%、源验证86.5%，低分已在源域出现；不是仅由目标场景变化造成。","",
        "## 场景及分组","",
        "D1–D6静态；D7/D8周围物体移动；D9/D10发射机移动。表内先对三个种子取均值，保留全部十场景。"]
    lines+=table(["场景","HStem","FR","Long-Patch","本地Ma","IB-RFF"],[
        [s,*(f"{scene.loc[s,m]:.3f}" for m in ("HStem-MHA","CM-LP-FR-MHA","Long-Patch-MHA",MA,"IB-RFF-stage2"))] for s in scene.index])
    lines+=table(["分组","HStem","FR","HStem−FR（pp）"],[
        [name,f"{summary.loc[('HStem-MHA',g),'accuracy_pct_mean']:.3f}",f"{summary.loc[('CM-LP-FR-MHA',g),'accuracy_pct_mean']:.3f}",
         f"{summary.loc[('HStem-MHA',g),'accuracy_pct_mean']-summary.loc[('CM-LP-FR-MHA',g),'accuracy_pct_mean']:+.3f}"]
        for g,name in (("static","静态六场景"),("dynamic","动态四场景"),("los","LOS五场景"),("nlos","NLOS五场景"))])
    lines+=["HStem按场景均值计算的最差场景为D9，88.883%；D10为89.417%。逐种子先取最差场景再平均为87.433%，这是另一种统计量，不与88.883%混用。seed5101在D9只有73.95%。","",
        "HStem seed5101的逐TX跨十场景平均召回率，TX37为62.15%、TX39为57.75%、TX33为72.50%。最高错误对包括TX39→TX37（526包）、TX33→TX36（416包），是设备判别不足的具体表现；这不能单独证明某种物理失真是根因。","",
        "## 外部基线的收敛审计","",
        "重新加载24组封存权重，在原训练验证数值设置下重算选模CE，与记录一致。以下为干净源训练／验证和目标均值；Shen的原选模验证另外使用固定AWGN，不能与干净验证混称。"]
    lines+=table(["方法","种子","干净源训练","干净源验证","选模验证","目标均值"],[
        [LABELS[r.method],r.seed,f"{r.train_clean_accuracy_pct:.2f}",f"{r.validation_clean_accuracy_pct:.2f}",
         f"{r.logged_selected_validation_accuracy_pct:.2f}",f"{seeds.loc[r.method,r.seed]:.3f}"] for r in convergence.itertuples()])
    lines+=["Ma seed5102在源训练、源验证、目标上都是10%，20,000个目标包全部预测为TX37。Shen seed5102/5103及WaveMLP前两个种子也未学到可靠源分类器。这些是当前冻结适配和训练配方下的真实结果，全部保留；它们不能作为原方法在成功复现时性能很低的证据。","",
        "FAN/IB-RFF的源验证较高，目标均值分别56.133%/59.400%，更符合明显源目标差距的情形。IB阶段相对对应FAN阶段平均增加3.267 pp，三个种子均增加；它们没有使用本轮A2，不能把与HStem的全部差距都归因于网络结构。","",
        "## 与Ma发表值的关系","",
        "Ma Figure9的Spec+Siamese十场景矢量提取均值约95.411%，D10约91.15%（论文一位小数为91.2%）。本轮HStem三种子均值92.105%，不能声称超过该发表参考。该数值是发表图提取，不是本地模型预测；本地360训练/40验证也与公开每类400源包的描述不完全相同。","",
        "[Ma原论文](https://arxiv.org/abs/2512.12070v1) · [矢量提取表](references/S53_MA_FIGURE9.csv)。","",
        "## 固定CFO诊断","",
        "按预登记在D1/D4/D9/D10各取每TX前10包，共400个唯一包；每个模型与种子追加±25/50/100/200 Hz。以下对三个种子、四场景、八个非零档位等权平均。它不是完整20,000包主测试结果。"]
    lines+=table(["方法","诊断干净准确率","扰动后准确率","全包决策翻转","干净正确包错误翻转"],[
        [LABELS[m],f"{clean.loc[m]:.3f}",*(f"{sweep.loc[m,k]:.3f}" for k in ("accuracy_pct","decision_flip_pct","clean_correct_error_flip_pct"))] for m in plan["active_methods"]])
    lines+=["HStem扰动后88.927%，FR为88.052%；但干净正确包错误翻转率HStem为7.692%，FR为4.473%，HStem没有在该稳定性指标上领先FR。不能据本轮主准确率领先就声称CFO鲁棒性也全面领先。","",
        "前导重复相关的CFO估计只有模976.5625 Hz的主值；不称绝对CFO，不据此改变增强范围。未增加正式训练或基于目标结果调参。","",
        "## 参数、计算与实测推理","",
        "RTX4060 Laptop，FP32张量，两项TF32开关关闭，12次预热和60次测量；GPU驻留IQ到logits，包含原生预处理，不包含CPU到GPU搬运。峰值为PyTorch分配显存，不是整个进程或整块GPU的占用。每方法使用seed5101封存权重。"]
    lines+=table(["方法","Batch","参数量","p50 ms","p95 ms","包/s","峰值MiB"],[
        [LABELS[r.method],r.batch,r.parameters,f"{r.p50_ms:.3f}",f"{r.p95_ms:.3f}",f"{r.packets_per_second:,.1f}",f"{r.torch_peak_allocated_mib:.1f}"] for r in costs.itertuples()])
    lines+=table(["方法","Tokenizer卷积MAC"],[[LABELS[r["method"]],f"{r['tokenizer_conv_macs']:,}"] for r in macs])
    lines+=["HStem B128吞吐为FR约1.95倍、峰值分配显存约少57.4%；相对Ma参数约少99.04%，B128吞吐约1.66倍。但B1 p95约3.360ms，慢于Ma的1.856ms；FAN/IB-RFF吞吐也高于HStem。因此不能宣称HStem在所有效率指标上最优。","",
        "原冻结目标评价继承setup，允许cuDNN使用TF32；训练验证和本次源收敛复算显式关闭TF32。当前保留原预测，不以改变数值设置替换结果。模式差异记录于 `analysis/S53_NUMERICAL_MODES.json`，应在最终复现说明中披露。","",
        "## 科学判断与下一步","",
        "本轮支持：既定A2-HStem在本协议上具有较好的平均识别能力；相对计算匹配FR的平均优势延续，批量效率优势成立。它还显示了渐进式结构在此训练设置下更容易学到有用TX分类器的现象。","",
        "本轮尚不支持：跨种子稳定或统计显著的FR优势、全面CFO稳定性优势、成功复现意义下战胜全部外部SOTA，以及独立接收机硬件因果结论。HStem92.105%的均值低于此前94%的研究期望，需保留这一判断；不能只用97.335%的最好种子。","",
        "优先定位既有权重中的源域优化失败及适配问题；本次不补种子、不新增正式训练、不根据目标表现删类或改增强。若以后修正，应另行登记并保留本轮结果。当前TIFS主稿不修改。","",
        "## 可复现交付","",
        "`results/`保存主评价表及封存；`analysis/`保存独立复算、源收敛、固定CFO、成本和数值模式；`evidence/`保存数据、协议及恢复登记；结果ZIP另含24组模型、训练轨迹、240份逐包logits/预测和完整训练日志。原始16.7GB数据ZIP和优化器恢复大文件不重复打入结果包，按官方来源及摘要重建。","",
        "论文矢量图的重新设计及LaTeX主稿替换不在本次完成状态内；当前交付数值报告和可直接复算的LaTeX表，不改变已确认图形风格或论文。"]
    (HERE/"S53_RESULTS.zh-CN.md").write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
    diag_start=lines.index("## 固定CFO诊断")
    diag_end=lines.index("## 科学判断与下一步")
    (HERE/"S53_DIAGNOSTICS.zh-CN.md").write_text("# S53 固定诊断与推理测量\n\n"+"\n".join(lines[diag_start:diag_end]).rstrip()+"\n",encoding="utf-8",newline="\n")
    tex=HERE/"tables"
    tex.mkdir(exist_ok=True)
    content=[r"% All three registered seeds; SD is optimization variation, not RX-level CI.",r"\begin{tabular}{lrrr}",r"\hline",r"Method & Accuracy (\%) & SD (pp) & Macro-F1 (\%) \\",r"\hline"]
    for m in plan["active_methods"]:
        row=summary.loc[m,"all"]
        content.append(f"{LABELS[m]} & {row.accuracy_pct_mean:.3f} & {row.accuracy_pct_sd:.3f} & {row.macro_f1_pct_mean:.3f}"+r" \\")
    content.extend([r"\hline",r"\end{tabular}",""])
    (tex/"s53_main_results.tex").write_text("\n".join(content),encoding="utf-8",newline="\n")
    environment=dict(python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),packages={p:importlib.metadata.version(p) for p in ("numpy","pandas","h5py")},
        code_base_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
    write_json(ANALYSIS/"S53_ENVIRONMENT.json",environment)
    print("S53 detailed result and diagnostic reports written",flush=True)


def package():
    plan=active_seal()
    destination=Path("D:/crossatten/outputs/S53_RESULTS.zip")
    destination.parent.mkdir(exist_ok=True)
    entries={}
    for p in HERE.rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix!=".pyc":
            entries["research/"+p.relative_to(HERE).as_posix()]=p
    for job in plan["jobs"]:
        for name in ("model.pt","history.csv","config.json","result.json"):
            entries[f"runs/{job['id']}/{name}"]=RUNS/job["id"]/name
    seal=json.loads((RESULTS/"S53_EVALUATION_SEAL.json").read_text(encoding="utf-8"))
    for record in seal["predictions"]:
        p=Path(record["path"])
        entries["predictions/"+p.name]=p
    for p in EXEC.glob("*.log"):
        if p.name.startswith(("S53_FORMAL","S53_ACTIVE","S53_POSTCHECK")):
            entries["logs/"+p.name]=p
    for p in (EXEC/"logs").rglob("*"):
        if p.is_file() and p.suffix in (".log",".json"):
            entries["logs/history/"+p.relative_to(EXEC/"logs").as_posix()]=p
    manifest=dict(status="TRAINING_AND_EVALUATION_VERIFIED_WITH_DIAGNOSTICS",methods=8,models=24,
        predictions=240,git_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        raw_data_included=False,resume_optimizer_snapshots_included=False,
        manuscript_figures_replaced=False,files=[])
    with ZipFile(destination,"w",compression=ZIP_DEFLATED,compresslevel=3) as z:
        for name,p in sorted(entries.items()):
            z.write(p,"S53_RESULTS/"+name)
            manifest["files"].append(dict(path=name,bytes=p.stat().st_size,sha256=digest(p)))
        z.writestr("S53_RESULTS/PACKAGE_MANIFEST.json",json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    with ZipFile(destination) as z:
        for record in manifest["files"]:
            with z.open("S53_RESULTS/"+record["path"]) as stream:
                from hashlib import file_digest
                assert file_digest(stream,"sha256").hexdigest()==record["sha256"],record["path"]
    value=digest(destination)
    destination.with_suffix(".zip.sha256").write_text(value+"  "+destination.name+"\n",encoding="utf-8")
    print("S53 result archive verified",str(destination),destination.stat().st_size,value,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--package",action="store_true")
    if p.parse_args().package:
        package()
    else:
        report()
