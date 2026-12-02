"""Freeze and authenticate the coverage-selected S49 protocol."""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import math
from pathlib import Path
import subprocess

from audit import CROP, GUARD, HERE, RECORDS, ROLES, ROOT, read_json, sha, write_csv, write_json

BASE = "5a5eb6291aeaae1fae00dfd678b21b87e879956d"
REG = HERE / "S49_22TX_PROTOCOL.json"
SOURCE = HERE / "S49_22TX_SOURCE_PACKETS.csv"
COHORT = HERE / "S49_22TX_COHORT.csv"
GATE = HERE / "S49_22TX_MODEL_GATE.json"
SMOKE = HERE / "S49_22TX_SMOKE.json"
SOURCE_CHECK = HERE / "S49_22TX_SOURCE_CHECK.json"
APPROVAL = "S49_22TX_AUTHORIZATION.json"
SCOPE = "S49_22TX_24_FITS_AND_SEALED_REPORT"
MODELS = ("HStem-MHA", "CM-LP-FR-MHA", "Long-Patch-MHA", "Shen-CE-common-band")
DIRECTIONS = (("RX1", "RX2"), ("RX2", "RX1"))
SEEDS = (5101, 5102, 5103)
MIN_COUNTS = {"train": 12, "validation": 6}
RECIPE = {
    "epochs": 200, "batch": 64, "drop_last": False, "optimizer": "AdamW",
    "learning_rate": .001, "weight_decay": .0005, "warmup_epochs": 5,
    "schedule": "S26 global-update warmup and cosine", "AWGN_snr_db": [0, 50],
    "snapshot_interval_updates": 25, "evaluation_batch": 128,
    "precision": "CUDA FP32, TF32 matmul off, cuDNN TF32 on",
    "checkpoint": "earliest minimum 22-TX-equal clean source validation CE",
    "training_weights": "fixed N/(22*n_y); arithmetic mean per batch",
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def text_hash(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def base_file(name):
    path = HERE / name
    baseline = subprocess.check_output(["git", "show", f"{BASE}:{path.relative_to(ROOT).as_posix()}"],
                                       cwd=ROOT)
    if hashlib.sha256(baseline.replace(b"\r\n", b"\n")).hexdigest() != text_hash(path):
        raise ValueError(f"Source archive changed since {BASE[:7]}: {name}")
    return path


def derive_cohort():
    counts_path = base_file("S49_SOURCE_COUNTS.csv")
    packets_path = base_file("S49_SOURCE_PACKETS.csv")
    records_path = base_file("S49_DOWNLOAD_MANIFEST.csv")
    access_path = base_file("S49_SOURCE_ACCESS.csv")
    counts = {(r["rx"], int(r["tx"]), r["role"]): int(r["accepted"]) for r in read_csv(counts_path)}
    expected = {(rx, tx, role) for rx, tx in RECORDS for role in MIN_COUNTS}
    if counts.keys() != expected:
        raise ValueError("Expected 25 physical IDs and both source roles on each receiver")
    records = {(r["rx"], int(r["tx"])):r["raw_sha256"] for r in read_csv(records_path)}
    packets = read_csv(packets_path)
    observed = Counter()
    unique = set()
    for r in packets:
        rx, tx, role, start = r["rx"], int(r["tx"]), r["role"], int(r["start_sample"])
        key = (rx, tx, role)
        identity = (*key, start)
        if key not in expected or identity in unique or r["raw_sha256"] != records[rx,tx]:
            raise ValueError(f"Invalid source manifest row {identity}")
        lo, hi = ROLES[role]
        if (int(r["crop_stop_exclusive"]) != start+CROP or
                int(r["guard_stop_exclusive"]) != start+CROP+GUARD or not lo<=start<start+CROP+GUARD<=hi):
            raise ValueError(f"Invalid source guard {identity}")
        unique.add(identity)
        observed[key] += 1
    if any(observed[key] != n for key,n in counts.items()):
        raise ValueError("Frozen source counts and per-packet archive disagree")
    ids = [tx for tx in range(1,26)
           if all(counts[rx,tx,r]>=n for rx,_ in DIRECTIONS for r,n in MIN_COUNTS.items())]
    if sorted(set(range(1,26))-set(ids)) != [10,18,19]:
        raise ValueError(f"Coverage rule did not yield the authorized physical IDs: {ids}")
    labels = {tx:y for y,tx in enumerate(ids)}
    rows = []
    for tx in range(1,26):
        row = {"physical_tx":tx, "label":labels.get(tx,""), "included":tx in labels}
        row.update({f"{rx}_{r}":counts[rx,tx,r] for rx,_ in DIRECTIONS for r in MIN_COUNTS})
        rows.append(row)
    write_csv(COHORT,rows)
    eligible = [{**r,"label":labels[int(r["tx"])]} for r in packets if int(r["tx"]) in labels]
    totals = Counter((r["rx"],r["role"]) for r in eligible)
    if [totals[rx,r] for rx,_ in DIRECTIONS for r in MIN_COUNTS] != [704,247,710,248]:
        raise ValueError(f"Unexpected 22-class packet totals: {totals}")
    write_csv(SOURCE,eligible)
    return ids, totals, (counts_path,packets_path,records_path,access_path,COHORT,SOURCE)


def freeze(model_dependencies):
    ids, totals, evidence = derive_cohort()
    gate, smoke = read_json(GATE), read_json(SMOKE)
    if gate["status"] != "PASS_SYNTHETIC_ONLY" or smoke["status"] != "PASS_SYNTHETIC_ONLY":
        raise ValueError("Pass synthetic interfaces, fresh/resume parity and access checks before freeze")
    if any(text_hash(ROOT/name) != digest for name,digest in smoke["code_sha256"].items()):
        raise ValueError("Source changed after the synthetic test")
    source_check = read_json(SOURCE_CHECK)
    if (source_check["status"]!="PASS_SOURCE_ONLY_NO_MODEL" or
            source_check["source_manifest_sha256"]!=text_hash(SOURCE) or
            source_check["source_loader_code_sha256"]!=text_hash(HERE/"train_22tx.py") or
            source_check["source_blocks_verified"]!=88 or source_check["target_numeric_iq_reads"]!=0):
        raise ValueError("Source-loader recheck is missing or stale")
    jobs = []
    for pairing in gate["paired_initialization"]:
        rx = pairing["source"]
        n = totals[rx,"train"]
        updates = math.ceil(n/RECIPE["batch"])*RECIPE["epochs"]
        for arm in MODELS:
            jobs.append({**pairing,"id":f"{rx}_to_{pairing['target']}_s{pairing['seed_label']}_{arm}",
                         "model":arm,"train_packets":n,"validation_packets":totals[rx,"validation"],
                         "updates":updates,"parameters":gate["model_specs"][arm]["parameters"]})
    if len(jobs)!=24 or sum(j["updates"] for j in jobs)!=55_200:
        raise ValueError("Fit matrix or budget changed")
    frozen_files = set(evidence) | {GATE,SMOKE,SOURCE_CHECK} | set(model_dependencies) | {
        HERE/"protocol_22tx.py", HERE/"train_22tx.py", HERE/"smoke_22tx.py",
        base_file("S49_REGISTRATION.draft.json"), base_file("audit.py"),
        ROOT/"07-wifi-osu/07-4-osu-detect.py",
    }
    write_json(REG,{
        "status":"FROZEN_AWAITING_AUTHOR_AUTHORIZATION", "base_commit":BASE,
        "dataset":"OSU Outdoor_DiffTx", "source_eligibility":MIN_COUNTS,
        "physical_tx_ids":ids,"excluded_tx_ids":[10,18,19],"label_by_tx":{str(tx):i for i,tx in enumerate(ids)},
        "source_totals":{rx:{r:totals[rx,r] for r in MIN_COUNTS} for rx,_ in DIRECTIONS},
        "source_windows_samples":ROLES,"crop_samples":CROP,"sfd_guard_samples":GUARD,
        "common_half_band_hz":62_500,"cfo_correction":"none","recipe":RECIPE,
        "jobs":jobs,"total_optimizer_updates":55_200,
        "target_access":"Only after all 24 weights, source histories and run configs are sealed and verified.",
        "target_low_coverage_below":8,
        "target_missing_rule":"Keep all 22 TXs. A missing class makes full-22 TX-equal accuracy and macro-F1 unavailable in that direction. Report counts, per-TX values and packet-equal accuracy.",
        "pair_report":"Report three paired seeds per direction and TX-equal effects, no population-RX inference.",
        "authorization_scope":SCOPE,
        "sha256_text_normalized_eol":{p.relative_to(ROOT).as_posix():text_hash(p) for p in sorted(frozen_files)},
    })
    print(f"Frozen {len(ids)} TX, 24 jobs, 55,200 updates. Protocol SHA-256 {text_hash(REG)}.",flush=True)


def authorized(execution):
    approval_path = execution / APPROVAL
    if not approval_path.is_file():
        raise PermissionError("Author authorization bound to the frozen 22-TX protocol is required")
    registration = read_json(REG)
    approval = read_json(approval_path)
    if (registration["status"] != "FROZEN_AWAITING_AUTHOR_AUTHORIZATION" or
            approval.get("author_confirmed") is not True or approval.get("scope") != SCOPE or
            approval.get("protocol_sha256") != text_hash(REG) or not str(approval.get("author") or "").strip()):
        raise PermissionError("Author authorization does not match the frozen protocol and scope")
    for name, digest in registration["sha256_text_normalized_eol"].items():
        if text_hash(ROOT/name) != digest:
            raise ValueError(f"Frozen source or input changed: {name}")
    return registration, {"protocol_sha256": text_hash(REG), "authorization_sha256":sha(approval_path)}
