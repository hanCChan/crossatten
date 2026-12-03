"""Build immutable S51 source folds and verify the linked S50 data and weights."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

from physical import HERE, ROOT, TAPS, FS, STRESS
import numpy as np
import torch
from run_experiment import sha, read_json, write_json, write_csv, load_arrays, verify_fit
from sync_packets import read_csv, raw_path

BASE = Path("D:/crossatten/.execution-s50")
OUT = Path("D:/crossatten/.execution-s51")
RAW = Path("D:/paper2/data/raw/osu_lora")
BUNDLE = BASE / "frozen"
PUB = HERE / "results"
SOURCE = ("train","validation")
SITES = ("location1","location2","location3")
S50_DIGEST = "618a26217c448829f0997bee9b3dce2da0a96e47416b3d2241cbfe8432ef5995"


def verified_arrays():
    reg = read_json(BUNDLE/"S50_REGISTRATION.json")
    if sha(BUNDLE/"S50_REGISTRATION.json") != S50_DIGEST or sha(BUNDLE/"S50_PACKET_FREEZE.json") != reg["cohort_sha256"]:
        raise ValueError("S50 protocol hash mismatch")
    for rel, digest in reg["code_sha256"].items():
        if sha256((ROOT/rel).read_text(encoding="utf-8").encode()).hexdigest() != digest:
            raise ValueError(f"S50 code changed: {rel}")
    freeze = read_json(BUNDLE/"S50_PACKET_FREEZE.json")
    for name,digest in freeze["audit_sha256"].items():
        if sha(BUNDLE/name) != digest:
            raise ValueError(name)
    return freeze["packet_arrays"]


def sealed_jobs():
    seal = read_json(BASE/"runs/S50_CHECKPOINT_SEAL.json")
    registration = read_json(BUNDLE/"S50_REGISTRATION.json")
    if seal["provenance"]["registration"] != S50_DIGEST or len(seal["fits"]) != 12:
        raise ValueError("Invalid seal")
    for job, fit in zip(registration["jobs"],seal["fits"],strict=True):
        if verify_fit(BASE/"runs"/job["id"],job,seal["provenance"]) != fit:
            raise ValueError(job["id"])
        yield job


def ledgers(roles):
    arrays = verified_arrays()
    rows = []
    for role in roles:
        entry = arrays[role]
        path = BUNDLE/entry["ledger"]
        if sha(path) != entry["ledger_sha256"]:
            raise ValueError(role)
        rows.extend(read_csv(path))
    return rows


def iq_arrays(roles):
    directory = BASE/("source" if set(roles)<=set(SOURCE) else "target")
    values = load_arrays(directory, roles, verified_arrays())
    return tuple(torch.cat([values[r][i] for r in roles]) for i in range(2))


def context(roles):
    rows = ledgers(roles)
    path = OUT/("edges_"+"_".join(roles)+".npz")
    ledger_digest = sha256("".join(r["iq_sha256"] for r in rows).encode()).hexdigest()
    if path.exists():
        with np.load(path,allow_pickle=False) as d:
            if str(d["ledger"]) != ledger_digest:
                raise ValueError("Boundary context ledger mismatch")
            return torch.from_numpy(d["x"]).cuda()
    result = np.empty((len(rows),2,2*TAPS),dtype=np.float32)
    by_file = {}
    for i,row in enumerate(rows):
        by_file.setdefault(row["relative_record"],[]).append((i,row))
    for name, entries in by_file.items():
        raw = raw_path(RAW,BASE/"indoor_supplement",name)
        if sha(raw) != entries[0][1]["raw_sha256"]:
            raise ValueError(f"Raw file changed: {name}")
        with raw.open("rb") as f:
            for i,r in entries:
                f.seek((int(r["start_sample"])-TAPS)*8)
                a = np.frombuffer(f.read((8192+2*TAPS)*8),dtype="<c8")
                if len(a)!=8192+2*TAPS or sha256(a[TAPS:-TAPS].tobytes()).hexdigest()!=r["iq_sha256"]:
                    raise ValueError("Packet context mismatch")
                edge = np.r_[a[:TAPS],a[-TAPS:]]
                result[i] = np.stack((edge.real,edge.imag))
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp,x=result,ledger=ledger_digest)
    tmp.replace(path)
    return torch.from_numpy(result).cuda()


def cfo_calibration(rows, train):
    # Class-conditional day-median displacements within fit-side days only.
    deltas = []
    for tx in range(1,11):
        groups = {}
        for i in train:
            row = rows[i]
            if int(row["tx"]) == tx:
                groups.setdefault(row["group"],[]).append(float(row["cfo_hz"]))
        centers = [np.median(v) for v in groups.values()]
        deltas.extend(abs(a-b) for k,a in enumerate(centers) for b in centers[:k])
    if not deltas:
        raise ValueError("No between-day source CFO comparison")
    q90 = float(np.quantile(deltas,.9))
    return {"source_day_pairs":len(deltas),"abs_day_median_difference_q90_hz":q90,
            "bound_hz":50 if q90<=50 else 150}


def prepare():
    PUB.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    rows = ledgers(SOURCE)
    records = {r["relative_record"]:r for r in read_csv(BUNDLE/"S50_RECORDS.csv")}
    ids = [r["iq_sha256"] for r in rows]
    if len(set(ids))!=4400:
        raise ValueError("Invalid source cohort")
    dates = sorted({records[r["relative_record"]]["date"] for r in rows})
    if len(dates)!=5 or not all(dates):
        raise ValueError("Expected five documented dates")
    # Split whole days in a fixed calendar pattern, retaining every eligible source packet.
    held = [[dates[0],dates[3]], [dates[1],dates[2],dates[4]]]
    fold_rows, specs = [], []
    for k,test_dates in enumerate(held):
        ix = {"train":[],"validation":[]}
        for i,r in enumerate(rows):
            date = records[r["relative_record"]]["date"]
            role = "validation" if date in test_dates else "train"
            ix[role].append(i)
            fold_rows.append(dict(fold=k,role=role,source_index=i,original_role=r["role"],
                                  tx=int(r["tx"]),date=date,record=r["relative_record"],
                                  raw_sha256=r["raw_sha256"],iq_sha256=r["iq_sha256"]))
        for field in ("raw_sha256","relative_record"):
            if {rows[i][field] for i in ix["train"]} & {rows[i][field] for i in ix["validation"]}:
                raise ValueError("Record leakage")
        coverage = {role:dict(sorted(Counter(int(rows[i]["tx"]) for i in indices).items())) for role,indices in ix.items()}
        if any(len(c)!=10 or min(c.values())<12 for c in coverage.values()):
            raise ValueError("Incomplete per-class coverage")
        specs.append(dict(fold=k,held_dates=test_dates,coverage=coverage,
                          train_packets=len(ix["train"]),validation_packets=len(ix["validation"]),
                          cfo=cfo_calibration(rows,ix["train"])))
    path = PUB/"S51_SOURCE_FOLDS.csv"
    write_csv(path,fold_rows)
    spec = dict(base_commit="4c9be38c801e1a656d961f1137acda93d0b41416",s50_registration=S50_DIGEST,
                ledger_sha256=sha(path),folds=specs,source_pool_cfo=cfo_calibration(rows,range(len(rows))),
                fit={"strategies":["A0","A1","A2","A3"],"seed_label":5101,"epochs":80,"batch":64,
                     "views_per_packet":2,"optimizer":"S50 AdamW and warmup/cosine",
                     "checkpoint":"lowest clean date-held TX-balanced cross entropy; earliest tie",
                     "pc":"zero epochs 1-5; linear ramp epochs 6-15 to 0.1, then fixed",
                     "channel":"probability 0.5 per view uses original Ma channel with its AWGN; remaining views legacy AWGN"},
                stress=list(STRESS),decision={"aggregation":"equal folds; TX-balanced clean and each stress; minimum individual raw-record accuracy",
                    "eligibility":"vs A0 clean >= -1 pp, mean stress >= +1 pp and mean worst record >= baseline",
                    "simplicity":"first eligible strategy within 1 pp of highest eligible stress; otherwise A0"},
                cfo_policy="smallest of 50/150 Hz covering fit-side 90th percentile of absolute same-TX day-median changes, capped at 150",
                rng="paired fit order, model init and per-epoch component streams; held stresses fixed across arms",
                code_sha256={p.name:sha(p) for p in [HERE/n for n in ("cohort.py","physical.py","screen.py")]})
    dest = PUB/"S51_B_REGISTRATION.json"
    if dest.exists() and read_json(dest)!=__import__("json").loads(__import__("json").dumps(spec)):
        raise ValueError("Registration already exists and differs")
    write_json(dest,spec)
    return spec


if __name__=="__main__":
    print(prepare())

