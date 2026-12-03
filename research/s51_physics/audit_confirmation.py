"""Read-only identity and exposure audit for possible later confirmation records."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import subprocess
from urllib.request import urlopen

from cohort import RAW, OUT, PUB, BUNDLE
from run_experiment import read_json, sha, write_csv, write_json

RESULTS = PUB/"final"
URL = "https://research.engr.oregonstate.edu/hamdaoui/RFFP-dataset/LoRa-Dataset/"


def inspect(relative):
    raw = RAW/relative
    meta_name = relative.with_suffix(".sigmf-meta")
    cache = OUT/"confirmation_metadata"/meta_name
    cache.parent.mkdir(parents=True,exist_ok=True)
    url = URL+meta_name.as_posix()
    result = dict(relative_record=relative.as_posix(),raw_exists=raw.is_file(),
                  raw_bytes=raw.stat().st_size if raw.is_file() else 0,
                  raw_sha256=sha(raw) if raw.is_file() else "",metadata_url=url,
                  metadata_sha256="",status="",tx="",model="",date="",sample_rate="",datatype="",
                  receiver="",description="",error="")
    try:
        if not cache.exists():
            with urlopen(url,timeout=20) as response:
                payload = response.read(64000)
            json.loads(payload)
            cache.write_bytes(payload)
        payload = cache.read_bytes()
        meta = json.loads(payload)["_metadata"]
        g,cap,a = meta["global"],meta["captures"][0],meta["annotations"][0]
        t = a["wines:transmitter"]
        result.update(metadata_sha256=sha256(payload).hexdigest(),status="metadata_verified",
                      tx=t["ID"]["Transmitter ID"],model=t["model"],date=cap["core:date"],
                      sample_rate=g["core:sample_rate"],datatype=g["core:datatype"],
                      receiver=a["wines:reciever"]["model"],description=g["core:description"])
        expected_tx = int(relative.parent.name[6:]) if relative.parent.name.startswith("Device") else int(relative.stem.split("_")[1])
        expected_model = "Fipy" if expected_tx in (4,5) else "LoPy4"
        if (int(result["tx"])!=expected_tx or result["model"]!=expected_model
                or result["sample_rate"]!="1 MS/s" or result["datatype"]!="cf32"
                or "B210" not in result["receiver"]):
            result["status"] = "identity_or_format_conflict"
    except Exception as error:
        result.update(status="metadata_unavailable",error=f"{type(error).__name__}: {error}")
    return result


def run():
    RESULTS.mkdir(parents=True,exist_ok=True)
    # Fixed ten-device, four-distance scope. Metadata and file digests only.
    paths = [Path("Diff_Distances_Setup",distance,f"IQ_{tx}.dat")
             for distance in ("5m","10m","15m","20m") for tx in range(1,11)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(inspect,paths))
    used = {}
    import csv
    for filename in ("S50_TRAIN_PACKETS.csv","S50_VALIDATION_PACKETS.csv",
                     "S50_LOCATION1_PACKETS.csv","S50_LOCATION2_PACKETS.csv","S50_LOCATION3_PACKETS.csv"):
        with (BUNDLE/filename).open(encoding="utf-8",newline="") as stream:
            for row in csv.DictReader(stream):
                used[row["raw_sha256"]] = row["relative_record"]
    for row in rows:
        row["s50_same_raw_file"] = used.get(row["raw_sha256"],"")
    write_csv(RESULTS/"S51_C_CONFIRMATION_RECORDS.csv",rows)
    extra = [Path("Diff_Days_Outdoor_Setup",day,f"Device{tx}","IQ_1.dat")
             for day in ("Day1","Day5") for tx in range(1,11)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        outdoor = list(pool.map(inspect,extra))
    write_csv(RESULTS/"S51_C_OUTDOOR_CANDIDATE_METADATA.csv",outdoor)
    # Restrict history searching to project code/results, never to protected IQ stores.
    searches = {}
    for label,root in (("current_research",Path(__file__).resolve().parents[2]/"research"),
                       ("legacy_outputs",Path("D:/paper2/outputs")),
                       ("legacy_code",Path("D:/paper2"))):
        command = ["rg","-l","-i","Diff_Distances_Setup|distance.LOCO|distances.Setup|Wired_DiffTx|Diff_Days_Outdoor_Setup",
                   "-g","*.py","-g","*.csv","-g","*.json","-g","*.md",
                   "-g","!data/**","-g","!.git/**",str(root)]
        result = subprocess.run(command,capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=90)
        if result.returncode not in (0,1):
            raise ValueError(result.stderr[:300])
        paths_found = [p for p in result.stdout.splitlines() if "s51_physics" not in p]
        searches[label] = dict(files=paths_found,match_count=len(paths_found),search_terms=command[3])
    write_json(RESULTS/"S51_C_EXPOSURE_SEARCH.json",searches)
    history_path = Path("D:/paper2/outputs/paper_ready_v3/final_tables/table3_deployment_shift.csv")
    with history_path.open(encoding="utf-8-sig",newline="") as stream:
        distance_history = [r for r in csv.DictReader(stream) if r["shift_type"]=="distance LOCO"]
    if len(distance_history)!=4:
        raise ValueError("Expected four historical distance folds")
    write_json(RESULTS/"S51_C_DISTANCE_HISTORY.json",dict(source=history_path.as_posix(),
                sha256=sha(history_path),rows=distance_history,
                status="ALL_FOUR_DISTANCES_HAVE_HISTORICAL_EVALUATION"))
    ok = sum(r["status"]=="metadata_verified" for r in rows)
    matches = sum(bool(r["s50_same_raw_file"]) for r in rows)
    lines = [
        "# S51-C 独立确认记录审计","",
        f"固定审计十台 TX × 四个距离的 40 份本地原始记录，逐文件计算 SHA-256，并核对官方 SigMF。成功读取 {ok}/40 份元数据。与 S50 源及三位置原始文件摘要重合 {matches} 份。清单保留请求失败和异常字段。","",
        "距离子集在官方 Setup 4 中为同一接收设置下的室外 5、10、15、20 m 采集，每设备每距离一段 20 s。元数据给出的 TX 编号和型号支持核对设备身份。序列号与跨子集发射机映射还应由作者记录佐证。 "
        "[OSU 采集论文 §III-D](https://arxiv.org/html/2201.02213#S3.SS4) · "
        "[官方距离目录](https://research.engr.oregonstate.edu/hamdaoui/RFFP-dataset/LoRa-Dataset/Diff_Distances_Setup/)","",
        "历史检索定位到四个距离的逐距离留出评价。D:/paper2/outputs/paper_ready_v3/final_tables/table3_deployment_shift.csv 已报告 5、10、15、20 m 全部距离的旧模型成绩，manifest_distances_leave_one_distance.csv 给出对应文件划分。原表摘要与四行记录保存在 S51_C_DISTANCE_HISTORY.json。这批距离数据具有历史评价暴露，后续复测属于开发比较。可见文本以外的研究者访问历史仍需作者确认。","",
        "Wired_DiffTx 在 S49 作为预留备选登记。另有公开室外跨日子集，可进一步检查设备身份、调制参数和历史暴露。当前审计范围停在身份与访问记录，尚无新增确认集的识别结果。冻结 A2 后的任何确认评价都应预先登记 TX、所有原始记录、处理和排除规则，并保存完整结果。 "
        "[官方室外跨日目录](https://research.engr.oregonstate.edu/hamdaoui/RFFP-dataset/LoRa-Dataset/Diff_Days_Outdoor_Setup/) · "
        "[S49 协议](../../../s49_osu_outdoor/S49_PROTOCOL.zh-CN.md)","",
        f"室外跨日候选另外检查 Day1 和 Day5、Device1–10 的 IQ_1 对应 20 份元数据，成功核对 {sum(r['status']=='metadata_verified' for r in outdoor)}/20 份。本地原始 IQ 已存在 {sum(r['raw_exists'] for r in outdoor)}/20 份。本轮历史关键词检索的原始命中清单随包保留。该检查只覆盖这 20 个公开记录，整体采集协议仍需核验，完整作者访问史仍需确认。",""
    ]
    (RESULTS/"S51_C_CONFIRMATION_AUDIT.zh-CN.md").write_text("\n".join(lines),encoding="utf-8",newline="\n")
    print(f"Confirmation identity audit: {ok}/40 SigMF metadata, {matches} S50 raw-file overlaps",flush=True)


if __name__=="__main__":
    run()
