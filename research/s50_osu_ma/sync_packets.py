"""Use opposite-slope LoRa chirps to align one fixed-length crop per event."""
from __future__ import annotations

import csv
from hashlib import sha256
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from audit_packets import CROP, GUARD, PHYSICS, module, read_json, sha, write_csv, write_json

CHIRP = 1024
MAX_SHIFT = CHIRP // 2
MAX_MODULO_HZ = 30.0
MAX_REFINED_SHIFT = 8.0
CONTEXT = 13 * CHIRP


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def raw_path(root, supplemental, relative):
    path = root / relative
    if not path.is_file():
        path = supplemental / relative
    return path


def aligned(physics, x, start):
    if start + CONTEXT > len(x):
        return {"reason": "missing synchronization context"}
    first = physics.joint_estimate(x[start:start + CONTEXT])
    offset = round(first["timing_samples"])
    identity = dict(detector_start=start, shift_samples=offset,
                    modulo_consistency_hz=first["modulo_consistency_hz"],
                    cfo_hz=first["joint_cfo_hz"])
    refined = start + offset
    if (abs(offset) > MAX_SHIFT or first["down_pair_first_chirp"] != 10
            or first["repeat_coherence"] < .8 or first["modulo_consistency_hz"] > MAX_MODULO_HZ
            or not 0 <= refined <= len(x) - CONTEXT):
        return {**identity, "reason": "timing/SFD/CFO evidence insufficient"}
    second = physics.joint_estimate(x[refined:refined + CONTEXT])
    quality = {**identity, "refined_residual_samples":second["timing_samples"]}
    if (not second["diagnostic_gate"] or abs(second["timing_samples"]) > MAX_REFINED_SHIFT
            or second["down_pair_first_chirp"] != 10):
        return {**quality, "reason": "aligned chirp/SFD verification failed"}
    return {**quality, "start_sample":refined, "stop_exclusive":refined+CROP,
            "sfd_guard_stop_exclusive":refined+CROP+GUARD,
            "iq_sha256":sha256(x[refined:refined+CROP].tobytes()).hexdigest()}


def inspect(group, raw, supplemental, cache, physics, code_hash):
    relative, rows = group
    source = raw_path(raw,supplemental,relative)
    x = np.memmap(source, dtype="<c8", mode="r")
    identity = {"raw_sha256": rows[0]["raw_sha256"], "code_sha256":code_hash,
                "starts":[int(row["start_sample"]) for row in rows]}
    key = cache/(relative.replace("/","__")+".json")
    if key.is_file() and (existing:=read_json(key))["identity"]==identity:
        return existing["accepted"],existing["rejected"]
    kept, rejected = [], []
    for row, start in zip(rows,identity["starts"],strict=True):
        result = aligned(physics,x,start)
        base = {k:row[k] for k in ("subset","group","tx","relative_record","raw_sha256")}
        if "reason" in result:
            rejected.append({**base,"detector_start":start,"reason":result["reason"],
                             "shift_samples":result.get("shift_samples"),
                             "refined_residual_samples":result.get("refined_residual_samples")})
        else:
            kept.append({**base,**result})
    write_json(key,{"identity":identity,"accepted":kept,"rejected":rejected})
    return kept,rejected


def run(raw,supplemental,execution,audit,output,workers):
    physics = module("s50_sync_physics",PHYSICS)
    grouped = defaultdict(list)
    for row in read_csv(audit/"S50_DETECTED_PACKETS.csv"):
        grouped[row["relative_record"]].append(row)
    cache = execution/"sync_cache"
    cache.mkdir(parents=True,exist_ok=True)
    worker = partial(inspect,raw=raw,supplemental=supplemental,cache=cache,physics=physics,
                     code_hash={p.name:sha(p) for p in (Path(__file__),PHYSICS)})
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(worker,grouped.items()))
    accepted = [row for a,_ in results for row in a]
    rejected = [row for _,r in results for row in r]
    if len({row["iq_sha256"] for row in accepted}) != len(accepted):
        raise ValueError("An aligned IQ crop occurs verbatim more than once")
    output.mkdir(parents=True,exist_ok=True)
    write_csv(output/"S50_ALIGNED_PACKETS.csv",accepted)
    if rejected:
        write_csv(output/"S50_SYNC_REJECTIONS.csv",rejected)
    print(json.dumps({"accepted":len(accepted),"rejected":len(rejected)}))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ("raw","supplemental","execution","audit","output"):
        parser.add_argument("--"+flag,type=Path,required=True)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    run(**vars(args))
