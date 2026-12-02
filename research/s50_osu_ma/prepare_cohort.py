"""Freeze fixed S50 packet roles and materialize their independently hashed IQ arrays."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from audit_packets import ENVIRONMENTS, SOURCES, TARGETS, sha, write_csv, write_json
from hashlib import sha256

from sync_packets import CROP, raw_path, read_csv

TRAIN, VALIDATION, TEST = 400, 40, 40
TXS = tuple(range(1, 11))
TX_MODELS = {tx:"Fipy" if tx in (4,5) else "LoPy4" for tx in TXS}
SOURCE_ROLES = ("train", "validation")
TARGET_ROLES = tuple(f"location{i}" for i in range(1, 4))
BASE_URL = "https://research.engr.oregonstate.edu/hamdaoui/RFFP-dataset/LoRa-Dataset/"


def ordered_source(row):
    number = int(Path(row["relative_record"]).stem.split("_")[1])
    return int(row["group"]), number, int(row["start_sample"])


def index_packets(audit, synchronized):
    records = {r["relative_record"]:r for r in read_csv(audit/"S50_RECORDS.csv")}
    source, target = defaultdict(list), defaultdict(list)
    for row in read_csv(synchronized/"S50_ALIGNED_PACKETS.csv"):
        path = row["relative_record"]
        tx = int(row["tx"])
        record = records[path]
        if (record["sha256"] != row["raw_sha256"] or record["tx_id"] != str(tx)
                or record["tx_model"] != TX_MODELS[tx] or "B210" not in record["receiver_model"]):
            raise ValueError(f"Raw hash or SigMF device identity mismatch in {path}")
        if row["subset"] == "indoor":
            if not path.startswith(SOURCES+"/") or record["environment"] != "room":
                raise ValueError(f"Invalid indoor identity in {path}")
            source[tx].append(row)
        else:
            location = int(row["group"])
            if not path.startswith(TARGETS+"/") or record["environment"] != ENVIRONMENTS[location-1]:
                raise ValueError(f"Invalid location identity in {path}")
            target[location,tx].append(row)
    coverage = [{"tx":tx,"eligible_source":len(source[tx]),"source_needed":TRAIN+VALIDATION,
                 **{f"eligible_location{i}":len(target[i,tx]) for i in range(1,4)}} for tx in TXS]
    return records, source, target, coverage


def select(source,target):
    selected = defaultdict(list)
    for tx in TXS:
        rows = sorted(source[tx],key=ordered_source)
        selected["train"].extend(rows[:TRAIN])
        selected["validation"].extend(rows[-VALIDATION:])
        for i, role in enumerate(TARGET_ROLES,1):
            selected[role].extend(sorted(target[i,tx],key=lambda r:int(r["start_sample"]))[:TEST])
    for role in selected:
        selected[role] = [{**row,"role":role,"zero_based_label":int(row["tx"])-1} for row in selected[role]]
    keys = [row["iq_sha256"] for rows in selected.values() for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Packet roles overlap")
    return selected


def materialize(rows, directory, role, root, supplemental, verified):
    values = np.empty((len(rows),2,CROP),dtype=np.float32)
    labels = np.asarray([row["zero_based_label"] for row in rows],dtype=np.int64)
    for i, row in enumerate(rows):
        relative = row["relative_record"]
        raw = raw_path(root,supplemental,relative)
        if relative not in verified:
            if sha(raw) != row["raw_sha256"]:
                raise ValueError(f"Raw IQ hash changed for {relative}")
            verified.add(relative)
        with raw.open("rb") as stream:
            stream.seek(8*int(row["start_sample"]))
            payload = stream.read(8*CROP)
        if len(payload) != 8*CROP or sha256(payload).hexdigest() != row["iq_sha256"]:
            raise ValueError(f"Aligned IQ crop changed for {relative}")
        x = np.frombuffer(payload,dtype="<c8")
        values[i,0],values[i,1] = x.real,x.imag
    expected = TRAIN if role=="train" else VALIDATION if role=="validation" else TEST
    if not np.array_equal(np.bincount(labels,minlength=10),np.full(10,expected)):
        raise ValueError(f"Invalid class support for {role}")
    destination = directory/f"{role}.npz"
    temporary = directory/f"{role}.tmp.npz"
    np.savez(temporary,x=values,y=labels)
    temporary.replace(destination)
    return {"filename":destination.name,"sha256":sha(destination),"packets":len(rows)}


def prepare(audit,synchronized,raw,supplemental,execution,output):
    records, source, target, coverage = index_packets(audit,synchronized)
    output.mkdir(parents=True,exist_ok=True)
    write_csv(output/"S50_FINAL_COVERAGE.csv",coverage)
    shortages = [row for row in coverage if row["eligible_source"]<TRAIN+VALIDATION
                 or any(row[f"eligible_location{i}"]<TEST for i in range(1,4))]
    if shortages:
        raise ValueError(f"Coverage below fixed counts: {shortages}")
    selected = select(source,target)
    hashes = {}
    verified = set()
    shared_source_files = set(r["relative_record"] for r in selected["train"]) & set(
        r["relative_record"] for r in selected["validation"])
    for role, rows in selected.items():
        manifest = output/f"S50_{role.upper()}_PACKETS.csv"
        write_csv(manifest,rows)
        directory = execution/("source" if role in SOURCE_ROLES else "target")
        directory.mkdir(parents=True,exist_ok=True)
        hashes[role] = {"ledger":manifest.name,"ledger_sha256":sha(manifest),
                        **materialize(rows,directory,role,raw,supplemental,verified)}
    downloads = []
    for record in records.values():
        path = record["relative_record"]
        if (supplemental/path).is_file() and not (raw/path).is_file():
            downloads.append({"relative_record":path,"raw_url":BASE_URL+path,
                              "metadata_url":BASE_URL+Path(path).with_suffix(".sigmf-meta").as_posix(),
                              "bytes":int(record["bytes"]),"sha256":record["sha256"],
                              "metadata_sha256":record["metadata_sha256"],"detected_packets":int(record["packets"])})
    if downloads:
        write_csv(output/"S50_SUPPLEMENTAL_DOWNLOADS.csv",downloads)
    evidence = [audit/"S50_RECORDS.csv", audit/"S50_COVERAGE.csv"]
    duplicates = audit/"S50_DUPLICATE_RECORDS.csv"
    if duplicates.is_file():
        evidence.append(duplicates)
    write_json(output/"S50_PACKET_FREEZE.json",{"packet_arrays":hashes,
              "audit_sha256":{item.name:sha(item) for item in evidence},
              "tx_ids":TXS,"tx_models":TX_MODELS,"validation_shares_capture_with_train":sorted(shared_source_files),
              "training_target_record_intersection":[],
              "target_packet_use":"fixed physical detector and synchronization only; no classification",
              "selected_source_groups":dict(Counter(r["group"] for r in selected["train"]))})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ("audit","synchronized","raw","supplemental","execution","output"):
        parser.add_argument("--"+flag,type=Path,required=True)
    prepare(**vars(parser.parse_args()))
