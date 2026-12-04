"""Publish preparation evidence without claiming a real-data freeze or results."""
from pathlib import Path
from hashlib import sha1
from datetime import datetime,timezone,timedelta
import argparse
import csv
import json
import math
import subprocess
from zipfile import ZipFile,ZIP_DEFLATED
from baseline_models import METHODS,recipe,ROOT,HERE
from dataset import PUB,EXEC,FILES,digest,write_csv,write_json


def snapshot():
    engineering=json.loads((PUB/"S53_ENGINEERING.json").read_text(encoding="utf-8"))
    checks={r["method"]:r for r in engineering["models"]}
    matrix=[]
    for method in METHODS:
        rule=recipe(method)
        for seed in (5101,5102,5103):
            matrix.append(dict(method=method,seed=seed,parameters=checks[method]["parameters"],
                real_degrees_of_freedom=checks[method]["real_degrees_of_freedom"],
                source_train_packets=3600,source_validation_packets=400,batch_unique_packets=rule["batch"],
                maximum_epochs=rule["epochs"],maximum_updates=math.ceil(3600/rule["batch"])*rule["epochs"],
                initialization="own FAN-stage1 selected weights" if method=="IB-RFF-stage2" else "random",
                status="NOT_STARTED_DATA_MISSING"))
    if sum(r["maximum_updates"] for r in matrix)!=311940:
        raise ValueError("Expanded budget differs")
    write_csv(PUB/"S53_BASELINE_MATRIX.csv",matrix)
    official=[]
    pin="00948769c05487315b88b7edf40d903fcf8e5b7d"
    for name,remote,blob in (
        ("official_readme.md","README.md","c5bdf0206170343d9e09b22d39561b00a9675aa2"),
        ("official_main.py","main.py","c9b891d79fb6a56b72d8438f531e1be0c1e3ec5d"),
        ("official_dataset_preparation.py","dataset_preparation.py","35811a2ebc72ab7430ede09dbf8d0715dea33ffc")):
        p=HERE/"references"/name
        payload=p.read_bytes()
        if sha1(b"blob "+str(len(payload)).encode()+b"\0"+payload).hexdigest()!=blob:
            raise ValueError("Official reference bytes differ")
        official.append(dict(path=name,bytes=len(payload),sha256=digest(p),git_blob_sha1=blob,
            url=f"https://github.com/gxhen/LoRa_RFFI/blob/{pin}/Openset_RFFI_TIFS/{remote}"))
    now=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    write_json(PUB/"S53_SOURCE_PROVENANCE.json",dict(inspected_at=now,official=official,
        data_url="https://ieee-dataport.org/open-access/lorarffidataset",doi="10.21227/qqt4-kz19",
        anonymous_access="Landing page accessible; dataset file requires free IEEE account login",
        archive_name="LoRa_RFFI.zip",archive_display_size="15.55 GB",raw_archive_sha256=None,
        protected_tmc2024_iq_opened=False,observed_license="CC BY-NC-SA 4.0 in official README",
        alternate_official_public_download_found=False))
    with (HERE/"references/S53_MA_FIGURE9.csv").open(encoding="utf-8",newline="") as f:
        reference=list(csv.DictReader(f))
    methods=list(dict.fromkeys(r["method"] for r in reference))
    lookup={(r["method"],r["scenario"]):r["accuracy_pct"] for r in reference}
    table=["% Published Figure 9 vector extraction only; no S53 local results.",
        "% Ma et al., arXiv:2512.12070v1, Fig. 9; verify precision before manuscript integration.",
        "\\begin{tabular}{lrrrrrr}","\\hline",
        "Scene & Spec+Siam. & CIS & CIS+Siam. & Spec & IQ+Siam. & IQ \\\\","\\hline"]
    for k in range(1,11):
        scene=f"D{k}"
        table.append(scene+" & "+" & ".join(lookup[(m,scene)] for m in methods)+" \\\\")
    table.extend(["\\hline","\\end{tabular}",""])
    (HERE/"references/ma_figure9_published.tex").write_text("\n".join(table),encoding="utf-8",newline="\n")
    if (PUB/"S53_DATA_FREEZE.json").exists():
        raise ValueError("Preparation-only status script must not overwrite real-data execution status")
    status=dict(status="BLOCKED_RAW_DATA",updated_at=now,formal_training_stages_completed=0,
        registered_for_execution=False,planned_training_stages=27,random_initializations=24,
        maximum_optimizer_updates=311940,missing_files=list(FILES.values()),
        source_data_sha256=None,target_prediction_count=0,
        completed=["official source and protocol review","9 synthetic model/gradient/optimizer entries",
            "5 representative checkpoint recovery entries","synthetic HDF5 layout and data guards",
            "27-stage source-only recipes prepared","D-drive filename and archive index search",
            "60 published Figure 9 bars extracted and rendered"],
        required_input="Official LoRa_RFFI.zip or the eleven required HDF5 files",
        expected_directory="D:/crossatten/data/shen_tifs2022",
        authorization="Already authorized after successful data verification; no additional routine approval required")
    write_json(PUB/"S53_PREPARATION_STATUS.json",status)
    report="""# S53 当前执行状态

**尚未启动正式训练：原始数据缺失，已完成可独立进行的准备与检查。**

作者指定补充 IB-RFF、WaveMLP 等已有基线后，形成 HStem、CM-LP-FR、Long-Patch、Ma、Shen-CIS-CE、FAN、IB-RFF、WaveMLP-adapted、ASKNet-LoRa 九种方法。三个种子共 27 个训练阶段、24 次随机初始化，另三次为 IB-RFF 对应 FAN 权重的第二阶段；总更新上限 311,940。实际登记尚未生成。

已完成：九种方法的原生 batch 合成前向、梯度、优化步骤；五条代表性路径的保存恢复一致性；纯合成 HDF5 的 I/Q、标签、包隔离及异常拒绝检查；原作者代码与已有适配代码固定；Ma Figure 9 全部 60 个发表数值及矢量图的提取和检查。以上均不产生正式科学训练或目标预测。

D 盘检索了 2,019,334 个文件和 223,560 个目录，另检查 11 个相关 ZIP 的成员表；未找到指定原始 HDF5 或官方压缩包。检索范围、排除目录与限制见 `evidence/S53_LOCAL_SEARCH.json`。检索没有读取其他 IQ 内容。

DataPort 官方页可访问，但 `LoRa_RFFI.zip`（页面标为 15.55 GB）需要免费 IEEE 账户登录下载。当前匿名会话没有可用下载链接；对原作者仓库及公开下载说明的核查未发现其他官方匿名下载途径。请将官方 ZIP 放在 `D:/crossatten/data/shen_tifs2022/`，或提供已有数据路径；不需要提供账户密码。

历史审计目前只证明本次检查未找到本地原始文件和 S53 实验输出。已有 S24 文献审计讨论过 TIFS 2022 的 triplet/登记方法，当前也已阅读发表结果，不能据此宣称整个研究历史从未暴露或本轮是盲测。实际文件历史身份与已有缓存之间的关系还需要文件到位后以摘要核验。

训练入口会先绑定实际数据和包清单；全部权重封存后才允许目标预测。当前没有数据 SHA-256、正式模型、目标准确率、正式推理测量或最终结果图。目标评价入口已编写，尚待真实数据与权重验证。最终机制诊断、实测成本、论文图表和结果 ZIP 也尚未完成。

当前论文、既有结果和受保护的六台 Shen TMC 2024 RX 保持原状态。作者已授权检查通过后继续执行，无需重复申请常规训练授权。
"""
    (HERE/"S53_STATUS.zh-CN.md").write_text(report,encoding="utf-8",newline="\n")
    print("S53 preparation evidence saved; formal training stages: 0/27",flush=True)


def package():
    destination=Path("D:/crossatten/outputs/S53_PREPARATION.zip")
    destination.parent.mkdir(parents=True,exist_ok=True)
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    files=[p for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix!=".pyc"]
    manifest=dict(status="PREPARATION_ONLY_NO_SCIENTIFIC_RESULTS",git_commit=head,
                  repository="https://github.com/hanCChan/crossatten",files=[])
    with ZipFile(destination,"w",compression=ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(files):
            name=str(p.relative_to(HERE)).replace("\\","/")
            z.write(p,"S53_PREPARATION/"+name)
            manifest["files"].append(dict(path=name,bytes=p.stat().st_size,sha256=digest(p)))
        z.writestr("S53_PREPARATION/PACKAGE_MANIFEST.json",json.dumps(manifest,indent=2,ensure_ascii=False)+"\n")
    with ZipFile(destination) as z:
        if z.testzip() is not None:
            raise ValueError("Preparation archive CRC error")
        for row in manifest["files"]:
            from hashlib import sha256
            if sha256(z.read("S53_PREPARATION/"+row["path"])).hexdigest()!=row["sha256"]:
                raise ValueError("Preparation archive member hash differs")
    destination.with_suffix(".zip.sha256").write_text(digest(destination)+"  "+destination.name+"\n",encoding="utf-8")
    print("S53 verified preparation archive",str(destination),destination.stat().st_size,digest(destination),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--package",action="store_true")
    args=p.parse_args()
    if args.package:
        package()
    else:
        snapshot()
