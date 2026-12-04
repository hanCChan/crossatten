"""Frozen S52 source-only strategy specification and shared physics adapters."""
from pathlib import Path
import sys
from datetime import datetime, timedelta, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/"research/s51_physics"))
import physical
from physical import torch, F, ARMS, MA, Channel, generator, logits_features, STRESS
from cohort import BASE, BUNDLE, OUT as PREVIOUS, PUB as PREVIOUS_PUB, SOURCE, SITES, verified_arrays
from run_experiment import (atomic_torch, build, cpu_model, exclusive, learning_rate, load_arrays, predict,
                            read_json, restore_rng, rng_state, setup, sha, shared_hash, stable_seed, verify_fit,
                            write_csv, write_json)
import screen as previous_screen

OUT = Path("D:/crossatten/.execution-s52")
PUB = HERE/"results"
FINAL = OUT/"final"


def views(x,strategy,channel,streams):
    batch = physical.augmented_views(x,"A3" if strategy=="A3" else "A2",150,channel,streams[:3])
    if strategy=="A4":
        batch[:len(x)] = physical.awgn(x,0,50,streams[3])
    return batch


def pc_weight(strategy,epoch):
    return .1*min(1.,max(0.,(epoch-5)/10)) if strategy=="A3" else 0.


def freeze():
    PUB.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    source = read_json(PREVIOUS_PUB/"S51_B_REGISTRATION.json")
    if sha(PREVIOUS_PUB/"S51_SOURCE_FOLDS.csv")!=source["ledger_sha256"]:
        raise ValueError("Original date folds changed")
    baseline = {}
    for arm in ("A2","A3"):
        for fold in (0,1):
            folder = PREVIOUS/"screen"/f"{arm}_fold{fold}"
            seal = read_json(folder/"seal.json")
            if any(sha(folder/name)!=digest for name,digest in seal["hashes"].items()):
                raise ValueError("Original screening seal changed")
            baseline[f"{arm}_fold{fold}"] = dict(seal_sha256=sha(folder/"seal.json"),
                                                held_records_sha256=sha(folder/"held_records.csv"))
    code = {p.name:sha(p) for p in (HERE/"balance_common.py",HERE/"balance_training.py",HERE/"screen_select.py")}
    spec = dict(base_commit="7f8b0db8b02c63bd6a3b9090fcb32ad13b58264f",
        exposure="Rule and A4 proposed after S51 target outcomes; source-only developmental selection",
        fold_sha256=source["ledger_sha256"],source_registration_sha256=sha(PREVIOUS_PUB/"S51_B_REGISTRATION.json"),
        s51_physics_sha256=sha(ROOT/"research/s51_physics/physical.py"),
        s51_c_seal_sha256=sha(PREVIOUS/"final/S51_C_CHECKPOINT_SEAL.json"),
        baseline=baseline,code_sha256=code,
        strategies={"A2":"reuse existing two-strong CE",
                    "A3":"reuse existing two-strong CE + cosine 0.1, epochs 1-5 zero then ramp 6-15",
                    "A4":"first view original AWGN 0-50 dB; second view exact A2 second view; mean CE"},
        screening=dict(new_jobs=2,strategy="A4",epochs=80,batch_unique=64,forward_views_per_packet=2,
                       initialization="S51-B-paired, seed label 5101, same two date folds",
                       stress=list(STRESS),checkpoint="minimum clean TX-balanced CE, earliest exact tie",
                       augmentation_rng="S51-view components 0-2 retained; separate component 3 for weak AWGN"),
        selection=dict(reference="A2",candidates=["A3","A4"],
            eligibility="EACH fold: clean and stress accuracy >= A2-1 pp; clean minimum-record accuracy >= A2+1 pp; clean record q10 >= A2",
            rank="maximize the lower of the two clean record q10 values, then mean minimum-record accuracy, then prefer A4 on exact ties, then mean stress",
            fallback="A2; reuse its nine identical sealed S51-C fits"),
        final=dict(jobs=read_json(PREVIOUS_PUB/"S51_SELECTED_RECIPE.json")["jobs"],
                   budget_updates=113400,budget_views=14400000,epochs=200,
                   checkpoint="minimum clean 400-packet source CE; earliest exact tie",
                   target="S50 fixed three locations, unified evaluation after all nine sealed",
                   ma_reference="sealed S50 local method",conditional="execute nine new fits for selected A3/A4; reuse S51-C for A2 fallback"))
    path=PUB/"S52_REGISTRATION.json"
    if path.exists():
        existing=read_json(path)
        for k,v in spec.items():
            if existing[k]!=v:
                raise ValueError(f"Existing registration changed: {k}")
        return existing
    write_json(path,dict(**spec,registered_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")))
    return read_json(path)


def verify_registration():
    spec=read_json(PUB/"S52_REGISTRATION.json")
    if any(sha(HERE/name)!=digest for name,digest in spec["code_sha256"].items()):
        raise ValueError("S52 frozen training code differs")
    if sha(ROOT/"research/s51_physics/physical.py")!=spec["s51_physics_sha256"]:
        raise ValueError("Original A2/A3 physics changed")
    if sha(PREVIOUS_PUB/"S51_SOURCE_FOLDS.csv")!=spec["fold_sha256"]:
        raise ValueError("Date fold changed")
    for key,entry in spec["baseline"].items():
        folder=PREVIOUS/"screen"/key
        if sha(folder/"seal.json")!=entry["seal_sha256"] or sha(folder/"held_records.csv")!=entry["held_records_sha256"]:
            raise ValueError("Screening reference changed")
    verified_arrays()
    return spec
