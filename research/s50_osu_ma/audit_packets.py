"""Audit one-physical-preamble crops on local OSU indoor and location captures."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/"research/s49_osu_outdoor"))
from audit import CROP, DETECTOR, FS, GUARD, PHYSICS, SAMPLES, candidates, module, read_json, sha, write_csv, write_json

SOURCES = "Diff_Days_Indoor_Setup"
TARGETS = "Diff_Locations_Setup"
ENVIRONMENTS = ("room", "outdoor", "office")


def baseline_records():
    for device in range(1,11):
        for day in range(1,6):
            yield ("indoor",day,device,Path(SOURCES,f"Day{day}",f"Device{device}","IQ_1.dat"))
        for location in range(1,4):
            yield ("location",location,device,Path(TARGETS,f"Location{location}",f"IQ_{device}.dat"))


def meta(raw, official):
    if raw.with_suffix(".sigmf-meta").is_file():
        return raw.with_suffix(".sigmf-meta"),"local"
    if official.is_file():
        return official,"official"
    return None,"missing"


def inspect_record(key, raw_root, supplemental, execution, detector, physics, code_hash):
    role, group, tx, path = key
    raw = raw_root/path
    if not raw.is_file() and supplemental is not None:
        raw = supplemental/path
    sidecar, meta_scope = meta(raw, execution/"official_metadata"/path.with_suffix(".sigmf-meta"))
    metadata = {}
    if sidecar is not None:
        d = read_json(sidecar).get("_metadata")
        g, cap, a = d["global"],d["captures"][0],d["annotations"][0]
        t = a["wines:transmitter"]
        receiver = a["wines:reciever"]["model"]
        s = g["core:description"].lower()
        environment = "office" if "office" in s else "outdoor" if "outdoor" in s else "room" if "indoor" in s or "room" in s else None
        metadata = {"metadata_sha256":sha(sidecar),"metadata_scope":meta_scope,
                    "tx_id":int(t["ID"]["Transmitter ID"]),"tx_model":t["model"],"date":cap["core:date"],
                    "fs":g["core:sample_rate"],"dtype":g["core:datatype"],"samples":int(a["core:sample_count"]),
                    "environment":environment,"record_id":t["ID"]["Transmission ID"],
                    "receiver_model":receiver,"frequency":cap["frequency"]}
        if (metadata["tx_id"]!=tx or metadata["fs"]!="1 MS/s" or metadata["dtype"]!="cf32"
                or metadata["samples"]!=SAMPLES or "B210" not in receiver or cap["frequency"]!="915 MHz"):
            raise ValueError(f"Source metadata contradicts {path}")
    record = {"subset":role,"group":group,"tx":tx,"relative_record":path.as_posix(),
              "metadata":metadata or None,"qualifying_packets":0,"coarse_rejections":0,"physics_probes":[]}
    if not raw.is_file() or raw.with_suffix(raw.suffix+".aria2").exists():
        return {**record,"status":"RAW_MISSING","sha256":None,"bytes":None},[],[]
    if raw.stat().st_size != 8*SAMPLES:
        raise ValueError(f"Unexpected raw byte length {raw}")
    cache = execution/"audit_cache"/Path(path.as_posix().replace("/","__")+".json")
    cache.parent.mkdir(parents=True,exist_ok=True)
    fingerprint = {"path":str(raw),"mtime_ns":raw.stat().st_mtime_ns,"metadata":metadata,"code_sha256":code_hash}
    if cache.exists():
        old = read_json(cache)
        if old["fingerprint"]==fingerprint:
            return old["record"],old["packets"],old["rejected"]
    digest = sha(raw)
    x = np.memmap(raw,mode="r",dtype="<c8")
    if not np.isfinite(x).all():
        raise ValueError(f"Nonfinite data in {path}")
    packets, matches = candidates(detector,x,0)
    rejections = matches
    compact = []
    starts = [hit["start"] for hit in packets]
    for hit in packets:
        start=hit["start"]
        compact.append({"subset":role,"group":group,"tx":tx,"relative_record":path.as_posix(),
                         "raw_sha256":digest,"start_sample":start,"stop_exclusive":start+CROP,
                         "sfd_guard_stop_exclusive":start+CROP+GUARD,"coherence":hit["coherence"],
                         "up_tone":hit["up_tone"],"down_tone":hit["down_tone"]})
    probes = []
    for index in sorted(set((0,len(starts)//2,len(starts)-1))) if starts else []:
        start=starts[index]
        if start+13*1024 <= len(x):
            probes.append({"start_sample":start,**physics.joint_estimate(x[start:start+13*1024])})
    record.update(status="VERIFIED_LOCAL_IQ",sha256=digest,bytes=raw.stat().st_size,qualifying_packets=len(packets),
                  coarse_rejections=len(rejections),physics_probes=probes,raw_origin="local" if raw.is_relative_to(raw_root) else "supplement",
                  duplicate_candidate_starts=sum(row["reason"].startswith("duplicate") for row in rejections),
                  minimum_separation_samples=min(np.diff(starts)).item() if len(starts)>=2 else None)
    diagnostics = [{"relative_record":path.as_posix(),"tx":tx,
                    "subset":role,"group":group,**r} for r in rejections]
    write_json(cache,{"fingerprint":fingerprint,"record":record,"packets":compact,"rejected":diagnostics})
    print(f"{path.as_posix()} {len(packets)} guarded preambles",flush=True)
    return record,compact,diagnostics


def exclude_duplicate_recordings(records):
    """Keep a single indoor copy only when the published transmitter labels agree."""
    by_hash = defaultdict(list)
    for record in records:
        if record["sha256"] is not None:
            by_hash[record["sha256"]].append(record)
    excluded, ledger = set(), []
    for digest, group in by_hash.items():
        if len(group) == 1:
            continue
        consistent = len({r["tx"] for r in group}) == 1 and all(r["subset"]=="indoor" for r in group)
        if consistent:
            original = min(group,key=lambda r:(r["raw_origin"]!="local",r["relative_record"]))
            reason = "same_tx_indoor_copy"
        else:
            original = None
            reason = "ambiguous_transmitter_or_capture_role"
        for record in group:
            path = record["relative_record"]
            retain = record is original
            ledger.append({"sha256":digest,"path":path,"subset":record["subset"],
                           "tx":record["tx"],"qualifying_before_dedup":record["qualifying_packets"],
                           "decision":"keep_one_copy" if retain else "exclude","reason":reason})
            if not retain:
                record.update(status="RAW_DUPLICATE_EXCLUDED",qualifying_packets=0)
                excluded.add(path)
    return excluded,ledger


def audit(raw_root,supplemental,execution,output,workers):
    detector=module("s50_inherited_detector",DETECTOR)
    physics=module("s50_packet_physics",PHYSICS)
    jobs=list(baseline_records())
    expected_paths={job[3] for job in jobs}
    for root in filter(None,(raw_root,supplemental)):
        for p in sorted((root/SOURCES).glob("Day*/Device*/IQ_*.dat")):
            m=re.fullmatch(r"IQ_(\d+)",p.stem)
            day,device=int(p.parent.parent.name[3:]),int(p.parent.name[6:])
            relative=p.relative_to(root)
            if m and day in range(1,6) and device in range(1,11) and relative not in expected_paths:
                jobs.append(("indoor",day,device,relative))
                expected_paths.add(relative)
    outputs = []
    code_hash={p.relative_to(ROOT).as_posix():sha(p) for p in (Path(__file__),DETECTOR,PHYSICS)}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(lambda j:inspect_record(j,raw_root,supplemental,execution,detector,physics,code_hash),jobs):
            outputs.append(result)
    records = [r[0] for r in outputs]
    excluded,duplicates = exclude_duplicate_recordings(records)
    packets = [row for record,group,_ in outputs if record["relative_record"] not in excluded for row in group]
    rejects = [l for r in outputs for l in r[2]]
    if len({(r["raw_sha256"],r["start_sample"]) for r in packets})!=len(packets):
        raise ValueError("Duplicated audited IQ boundaries or file reuse")
    totals = Counter((p["subset"],p["group"],p["tx"]) for p in packets)
    coverage = []
    for tx in range(1,11):
        sources = [totals["indoor",d,tx] for d in range(1,6)]
        targets = [totals["location",l,tx] for l in range(1,4)]
        coverage.append({"tx":tx,**{f"day{i}":n for i,n in enumerate(sources,1)},
                         "source_total":sum(sources),**{f"loc{i}":n for i,n in enumerate(targets,1)}})
    output.mkdir(parents=True,exist_ok=True)
    audit_rows = [{"subset":r["subset"],"group":r["group"],"tx":r["tx"],"relative_record":r["relative_record"],
                   "status":r["status"],"bytes":r["bytes"],"sha256":r["sha256"],"packets":r["qualifying_packets"],
                   "rejected":r["coarse_rejections"],**{k:(r["metadata"] or {}).get(k) for k in (
                    "metadata_sha256","metadata_scope","tx_id","tx_model","date","fs","dtype","samples","environment","record_id","receiver_model","frequency")}}
                  for r in records]
    write_csv(output/"S50_RECORDS.csv",audit_rows)
    write_csv(output/"S50_COVERAGE.csv",coverage)
    write_csv(output/"S50_DETECTED_PACKETS.csv",packets)
    if rejects:
        write_csv(output/"S50_DETECTOR_REJECTIONS.csv",rejects)
    if duplicates:
        write_csv(output/"S50_DUPLICATE_RECORDS.csv",duplicates)
    write_json(output/"S50_PACKET_AUDIT.json",
               {"code_sha256":code_hash,"raw_records":sum(r["sha256"] is not None for r in records),
                "raw_bytes":sum(r["bytes"] or 0 for r in records),"numeric_iq_access":"fixed detector only, no model predictions",
                "new_fits":0,"scientific_inference":0,"counts":coverage,"duplicate_record_files":len(excluded),"records":records})
    print(json.dumps(coverage),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--execution",type=Path,required=True)
    p.add_argument("--supplemental",type=Path)
    p.add_argument("--output",type=Path,default=HERE)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    audit(a.raw.resolve(),a.supplemental.resolve() if a.supplemental else None,a.execution.resolve(),a.output.resolve(),a.workers)
