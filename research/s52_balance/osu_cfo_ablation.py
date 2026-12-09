"""Paired OSU source-only A2 augmentation ablation: zero synthetic CFO only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
S51 = ROOT / "research/s51_physics"
S50 = ROOT / "research/s50_osu_ma"
sys.path.insert(0, str(S51))
sys.path.insert(0, str(S50))

import physical
from cohort import BASE, BUNDLE, OUT as S51_EXEC, PUB as S51_PUB
from cohort import SITES, SOURCE, ledgers, verified_arrays
from run_experiment import (atomic_torch, build, cpu_model, learning_rate, load_arrays,
                            metrics, predict, read_json, restore_rng, rng_state, setup,
                            sha, shared_hash, stable_seed, verify_fit, write_csv, write_json)
from train_final import initialize


PUB = Path(__file__).resolve().parent / "results"
EXEC = Path("D:/crossatten/.execution-s66-osu-cfo")
RUNS = EXEC / "runs"
REGISTRATION = PUB / "OSU_CFO_ABLATION_REGISTRATION.json"
FIT_SEAL = PUB / "OSU_CFO_ABLATION_FITS_SEAL.json"
EVAL_SEAL = PUB / "OSU_CFO_ABLATION_EVALUATION_SEAL.json"
SEED_LABELS = (5101, 5102, 5103)
ARMS = ("HStem-MHA", "CM-LP-FR-MHA")
ENVIRONMENT = {"location1": "indoor", "location2": "outdoor", "location3": "office"}


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def write_json_atomic(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8", newline="\n")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def no_cfo_views(x, channel, rngs):
    """Use exact S51 A2 draws, consuming the CFO draw but fixing its value to zero."""
    batch = physical.torch.cat((x, x))
    oscillation, propagation, gaussian = rngs
    # Keep the original component RNG sequence and phase draws paired with A2.
    cfo_draw = physical.torch.rand((len(batch), 1), device=batch.device,
                                   generator=oscillation)
    del cfo_draw
    phase = (2 * physical.torch.rand((len(batch), 1), device=batch.device,
                                     generator=oscillation) - 1) * math.pi
    hz = physical.torch.zeros_like(phase)
    batch = physical.rotate(batch, hz, phase)
    use_channel = physical.torch.rand(len(batch), device=batch.device,
                                      generator=propagation) < .5
    ordinary = physical.awgn(batch, 0, 50, gaussian)
    if use_channel.any():
        ordinary[use_channel] = physical.channels(
            channel(physical.complex_iq(batch[use_channel]), propagation))
    return ordinary


def jobs_and_parent():
    arrays = verified_arrays()
    parent_jobs, parent_provenance = __import__("train_final").protocol(arrays)
    by_key = {(job["arm"], job["seed_label"]): job for job in parent_jobs}
    jobs = []
    for arm in ARMS:
        for label in SEED_LABELS:
            original = by_key[(arm, label)]
            job = dict(original)
            job["id"] = f"{arm}__A2-no-CFO__{label}"
            job["augmentation"] = "A2-no-CFO"
            job["only_change_from_A2"] = "additional synthetic CFO bound changed from +/-150 Hz to exactly 0 Hz"
            jobs.append(job)
    return jobs, parent_provenance, arrays


def register():
    jobs, parent_provenance, arrays = jobs_and_parent()
    deps = {
        "runner": sha(Path(__file__)),
        "s51_train_final.py": sha(S51 / "train_final.py"),
        "s51_physical.py": sha(S51 / "physical.py"),
        "s51_cohort.py": sha(S51 / "cohort.py"),
        "s50_run_experiment.py": sha(S50 / "run_experiment.py"),
        "s50_packet_freeze": sha(BUNDLE / "S50_PACKET_FREEZE.json"),
        "s51_a2_source_recipe": sha(S51_PUB / "S51_SELECTED_RECIPE.json"),
        "s51_c_fit_seal": sha(S51_EXEC / "final/S51_C_CHECKPOINT_SEAL.json"),
    }
    spec = dict(
        status="FROZEN_AUTHORIZED",
        registered_at=now(),
        authority="User instruction in this session: execute the two predeclared OSU A2-no-CFO ablations, three fixed seeds each.",
        objective="Mechanism diagnostic only; compare OSU A2 with and without synthetic CFO augmentation; do not replace the frozen cross-dataset main table.",
        dataset="OSU LoRa, one B210 receiver, Device1-10, indoor/outdoor/office target locations",
        protocol=dict(train_packets=4000, source_validation_packets=400,
                      target_packets_per_location=400, classes=10,
                      seeds=list(SEED_LABELS), source_roles=list(SOURCE),
                      source_freeze_sha256=sha(BUNDLE / "S50_PACKET_FREEZE.json"),
                      source_npz_sha256={role: arrays[role]["sha256"] for role in SOURCE},
                      target_selection="never used in fits; evaluate once after all six fit hashes pass"),
        fixed_recipe=dict(architecture="four-stage HStem / compute-matched FR tokenizer; 32 tokens; two PlainMHA blocks; BN/GELU; 10 classes",
                          optimizer="AdamW lr=0.001, weight_decay=0.0005",
                          schedule="S50 AdamW five-epoch warmup plus cosine schedule",
                          epochs=200, batch_unique_packets=64, updates_per_epoch=63,
                          updates_per_fit=12600, views_per_packet=2,
                          checkpoint="minimum clean source-validation CE; earliest tie",
                          augmentation="S51 A2: keep random phase, 50% original Ma channel branch with its native noise, and 0-50 dB AWGN branch; only added synthetic CFO is fixed to 0 Hz. The CFO RNG draw is consumed so the phase and subsequent streams remain paired."),
        parent_provenance=parent_provenance,
        jobs=jobs,
        fit_count=len(jobs),
        new_optimizer_updates=len(jobs) * 12600,
        target_selection="none",
        main_table_policy="All six results are supplemental; do not alter frozen model selection, final checkpoint, or main-table scores.",
        code_sha256=deps,
    )
    if REGISTRATION.exists():
        old = read_json(REGISTRATION)
        if {k: v for k, v in old.items() if k != "registered_at"} != {k: v for k, v in spec.items() if k != "registered_at"}:
            raise ValueError("Keep the existing OSU CFO-ablation registration; it differs")
        return old
    PUB.mkdir(parents=True, exist_ok=True)
    write_json_atomic(REGISTRATION, spec)
    return spec


def verify_registration():
    spec = read_json(REGISTRATION)
    current = register()
    if spec != current:
        raise ValueError("Registration changed")
    expected_deps = spec["code_sha256"]
    actual = {
        "runner": sha(Path(__file__)),
        "s51_train_final.py": sha(S51 / "train_final.py"),
        "s51_physical.py": sha(S51 / "physical.py"),
        "s51_cohort.py": sha(S51 / "cohort.py"),
        "s50_run_experiment.py": sha(S50 / "run_experiment.py"),
        "s50_packet_freeze": sha(BUNDLE / "S50_PACKET_FREEZE.json"),
        "s51_a2_source_recipe": sha(S51_PUB / "S51_SELECTED_RECIPE.json"),
        "s51_c_fit_seal": sha(S51_EXEC / "final/S51_C_CHECKPOINT_SEAL.json"),
    }
    if actual != expected_deps:
        raise ValueError("A2 parent code, freeze, or fit seal changed")
    return spec


def verify_no_cfo_fit(folder, job, provenance):
    result = read_json(folder / "result.json")
    if result["job"] != job or result["provenance"] != provenance:
        raise ValueError("No-CFO fit job/provenance mismatch: " + job["id"])
    for filename, digest in result["sealed_sha256"].items():
        if sha(folder / filename) != digest:
            raise ValueError(f"Fit artifact hash mismatch: {job['id']}/{filename}")
    if (result["status"] != "COMPLETE" or result["epochs_completed"] != 200
            or result["updates"] != 12600 or result["training_views"] != 1_600_000
            or set(result["sealed_sha256"]) != {"model.pt", "history.csv", "config.json"}):
        raise ValueError("Incomplete no-CFO fit: " + job["id"])
    return result


def fit(job, source_arrays, provenance):
    folder = RUNS / job["id"]
    if (folder / "result.json").is_file():
        return verify_no_cfo_fit(folder, job, provenance)
    folder.mkdir(parents=True, exist_ok=True)
    model, optimizer, order, spare = initialize(job)
    cfg = dict(job=job, provenance=provenance, augmentation_implementation_sha256=sha(Path(__file__)),
               torch=str(physical.torch.__version__), cuda=physical.torch.version.cuda,
               cudnn=physical.torch.backends.cudnn.version(), gpu=physical.torch.cuda.get_device_name(),
               fp32=True, tf32=False)
    (x, y), (vx, vy) = [source_arrays[role] for role in SOURCE]
    channel = physical.Channel("cuda")
    latest = folder / "resume.pt"
    if latest.is_file():
        state = physical.torch.load(latest, map_location="cpu", weights_only=True)
        if state["config"] != cfg or read_json(folder / "config.json") != cfg:
            raise ValueError("Resume state does not match registered no-CFO job")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"], order, spare)
        history, best, best_epoch, best_ce = [state[k] for k in ("history", "best", "best_epoch", "best_ce")]
        del state
    else:
        write_json_atomic(folder / "config.json", cfg)
        history, best, best_epoch, best_ce = [], None, 0, float("inf")

    for epoch in range(len(history) + 1, 201):
        model.train()
        streams = [physical.generator(stable_seed("S51-view", job["seed"], epoch, n)) for n in range(3)]
        indices = physical.torch.randperm(len(y), generator=order, device="cuda").split(job["batch_unique_packets"])
        if len(indices) != 63:
            raise ValueError("Unexpected source batch count")
        total = physical.torch.zeros((), device="cuda")
        for step, ids in enumerate(indices):
            optimizer.param_groups[0]["lr"] = learning_rate((epoch - 1) * 63 + step, 63, 200)
            views = no_cfo_views(x[ids], channel, streams)
            loss = physical.F.cross_entropy(model(views), y[ids].repeat(2))
            if not physical.torch.isfinite(loss):
                raise ValueError("Nonfinite no-CFO training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(ids)
        validation_logits = predict(model, job["arm"], vx)
        validation_ce = float(physical.F.cross_entropy(validation_logits, vy))
        if not math.isfinite(validation_ce):
            raise ValueError("Nonfinite source validation CE")
        if validation_ce < best_ce:
            best, best_epoch, best_ce = cpu_model(model), epoch, validation_ce
        history.append(dict(epoch=epoch, training_loss=float(total / len(y)),
                            source_validation_ce=validation_ce,
                            source_validation_accuracy=float((validation_logits.argmax(1) == vy).float().mean()),
                            learning_rate=optimizer.param_groups[0]["lr"]))
        state = dict(config=cfg, model=cpu_model(model), optimizer=optimizer.state_dict(),
                     rng=rng_state(order, spare), history=history, best=best,
                     best_epoch=best_epoch, best_ce=best_ce)
        atomic_torch(latest, state)
        if epoch == 1 or epoch % 10 == 0:
            print(f"{job['id']} epoch {epoch}/200, source CE {validation_ce:.6f}, best epoch {best_epoch}", flush=True)

    write_csv(folder / "history.csv", history)
    atomic_torch(folder / "model.pt", best)
    result = dict(status="COMPLETE", job=job, provenance=provenance,
                  selected_epoch=best_epoch, validation_ce=best_ce, epochs_completed=len(history),
                  updates=len(history) * 63, training_views=2 * len(y) * len(history),
                  sealed_sha256={name: sha(folder / name) for name in ("model.pt", "history.csv", "config.json")})
    write_json_atomic(folder / "result.json", result)
    return verify_no_cfo_fit(folder, job, provenance)


def fit_all():
    registration = verify_registration()
    jobs = registration["jobs"]
    parent_seal = read_json(S51_EXEC / "final/S51_C_CHECKPOINT_SEAL.json")
    parent_provenance = parent_seal["provenance"]
    parent_fits = {fit["job"]["id"]: fit for fit in parent_seal["fits"]}
    for arm in ARMS:
        for seed in SEED_LABELS:
            parent_id = f"{arm}__{seed}"
            if parent_id not in parent_fits:
                raise ValueError("Missing paired A2 parent checkpoint: " + parent_id)
            verify_fit(S51_EXEC / "final" / parent_id, parent_fits[parent_id]["job"], parent_provenance)
    provenance = dict(registration_sha256=sha(REGISTRATION),
                      s51_a2_checkpoint_seal_sha256=sha(S51_EXEC / "final/S51_C_CHECKPOINT_SEAL.json"),
                      source_array_sha256={role: registration["protocol"]["source_npz_sha256"][role] for role in SOURCE},
                      source_only=True, target_accessed=False)
    source_arrays_manifest = verified_arrays()
    source_arrays = load_arrays(BASE / "source", SOURCE, source_arrays_manifest)
    RUNS.mkdir(parents=True, exist_ok=True)
    results = []
    for job in jobs:
        results.append(fit(job, source_arrays, provenance))
    if len(results) != 6 or sum(r["updates"] for r in results) != 75600:
        raise ValueError("The registered six-fit cohort is incomplete")
    seal = dict(status="ALL_SIX_SOURCE_FITS_SEALED", sealed_at=now(),
                registration_sha256=sha(REGISTRATION), provenance=provenance,
                fit_count=6, total_updates=sum(r["updates"] for r in results), fits=results,
                target_data_accessed=False, raw_IQ_included=False)
    write_json_atomic(FIT_SEAL, seal)
    print("All six source-only OSU no-CFO fits sealed", flush=True)


def verify_fit_seal():
    registration = verify_registration()
    seal = read_json(FIT_SEAL)
    if seal["status"] != "ALL_SIX_SOURCE_FITS_SEALED" or seal["fit_count"] != 6 or seal["registration_sha256"] != sha(REGISTRATION):
        raise ValueError("Six-fit seal missing or invalid")
    for job, result in zip(registration["jobs"], seal["fits"], strict=True):
        verify_no_cfo_fit(RUNS / job["id"], job, seal["provenance"])
    if sum(fit["updates"] for fit in seal["fits"]) != 75600:
        raise ValueError("Cohort update budget mismatch")
    return registration, seal


@physical.torch.inference_mode()
def evaluate():
    if EVAL_SEAL.exists():
        existing = read_json(EVAL_SEAL)
        if existing.get("status") != "PASS":
            raise ValueError("An existing OSU evaluation seal is invalid")
        for filename, digest in existing["files_sha256"].items():
            if sha(PUB / filename) != digest:
                raise ValueError("A sealed OSU no-CFO evaluation artifact changed")
        print("Existing OSU no-CFO target evaluation verified; target arrays were not reopened", flush=True)
        return
    registration, fit_seal = verify_fit_seal()
    target_manifest = verified_arrays()
    target = load_arrays(BASE / "target", SITES, target_manifest)
    target_ledgers = {site: ledgers((site,)) for site in SITES}
    reference = {}
    ref_rows = []
    with (S51_PUB / "final/S51_C_SITE_PER_SEED.csv").open(encoding="utf-8", newline="") as stream:
        ref_rows = list(csv.DictReader(stream))
    for row in ref_rows:
        if row["model"] in ARMS:
            reference[(row["model"], int(row["seed"]), row["location"])] = row
    per_seed, per_tx, predictions = [], [], []
    parent_seal = read_json(S51_EXEC / "final/S51_C_CHECKPOINT_SEAL.json")
    parent_provenance = parent_seal["provenance"]
    torch = physical.torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for job in registration["jobs"]:
        model = build(job["arm"], job["seed"]).cuda().eval()
        model.load_state_dict(torch.load(RUNS / job["id"] / "model.pt", map_location="cpu", weights_only=True))
        for site in SITES:
            x, y = target[site]
            logits = predict(model, job["arm"], x)
            values, matrix = metrics(logits, y)
            ref = reference[(job["arm"], job["seed_label"], site)]
            per_seed.append(dict(method=job["arm"] + "-A2-no-CFO", arm=job["arm"], seed=job["seed_label"],
                                 location=site, environment=ENVIRONMENT[site], packets=len(y),
                                 accuracy_pct=values["accuracy_pct"], macro_f1_pct=values["macro_f1_pct"],
                                 paired_A2_accuracy_pct=float(ref["accuracy_pct"]),
                                 paired_A2_macro_f1_pct=float(ref["macro_f1_pct"]),
                                 paired_accuracy_delta_pp=values["accuracy_pct"] - float(ref["accuracy_pct"]),
                                 paired_macro_f1_delta_pp=values["macro_f1_pct"] - float(ref["macro_f1_pct"]),
                                 selected_epoch=next(r["selected_epoch"] for r in fit_seal["fits"] if r["job"]["id"] == job["id"])))
            for tx in range(10):
                count = sum(matrix[tx])
                per_tx.append(dict(method=job["arm"] + "-A2-no-CFO", arm=job["arm"], seed=job["seed_label"],
                                   location=site, environment=ENVIRONMENT[site], tx=tx + 1, packets=count,
                                   correct=matrix[tx][tx], recall_pct=100 * matrix[tx][tx] / count))
            guesses = logits.argmax(1).tolist()
            for index, (truth, guess, packet) in enumerate(zip(y.tolist(), guesses, target_ledgers[site], strict=True)):
                if int(packet["zero_based_label"]) != int(truth) or int(packet["tx"]) != int(truth) + 1:
                    raise ValueError("Target packet/label ledger mismatch")
                predictions.append(dict(method=job["arm"] + "-A2-no-CFO", arm=job["arm"], seed=job["seed_label"],
                                        location=site, packet_index=index, iq_sha256=packet["iq_sha256"], tx=int(truth) + 1,
                                        pred_tx=int(guess) + 1, correct=int(truth == guess)))
        del model
        torch.cuda.empty_cache()
        print("Evaluated sealed no-CFO checkpoint", job["id"], flush=True)

    # Fixed-location averages: first average the three seeds within each location,
    # then weight the three locations equally, matching the frozen OSU reporting rule.
    location_summary = []
    for arm in ARMS:
        for site in SITES:
            cells = [r for r in per_seed if r["arm"] == arm and r["location"] == site]
            location_summary.append(dict(method=arm + "-A2-no-CFO", arm=arm, location=site,
                environment=ENVIRONMENT[site], accuracy_mean_pct=statistics.mean(r["accuracy_pct"] for r in cells),
                accuracy_seed_sd_pp=statistics.stdev(r["accuracy_pct"] for r in cells),
                macro_f1_mean_pct=statistics.mean(r["macro_f1_pct"] for r in cells),
                macro_f1_seed_sd_pp=statistics.stdev(r["macro_f1_pct"] for r in cells),
                paired_accuracy_delta_mean_pp=statistics.mean(r["paired_accuracy_delta_pp"] for r in cells),
                paired_macro_f1_delta_mean_pp=statistics.mean(r["paired_macro_f1_delta_pp"] for r in cells)))

    overall = []
    for arm in ARMS:
        cells = [r for r in per_seed if r["arm"] == arm]
        by_seed = []
        for seed in SEED_LABELS:
            seeded = [r for r in cells if r["seed"] == seed]
            base_acc = statistics.mean(r["paired_A2_accuracy_pct"] for r in seeded)
            base_f1 = statistics.mean(r["paired_A2_macro_f1_pct"] for r in seeded)
            by_seed.append(dict(seed=seed,
                accuracy=statistics.mean(r["accuracy_pct"] for r in seeded),
                macro_f1=statistics.mean(r["macro_f1_pct"] for r in seeded),
                a2_accuracy=base_acc, a2_macro_f1=base_f1))
        overall.append(dict(method=arm + "-A2-no-CFO", arm=arm, seed_count=3, location_count=3,
            accuracy_mean_pct=statistics.mean(r["accuracy"] for r in by_seed),
            accuracy_seed_sd_pp=statistics.stdev(r["accuracy"] for r in by_seed),
            macro_f1_mean_pct=statistics.mean(r["macro_f1"] for r in by_seed),
            macro_f1_seed_sd_pp=statistics.stdev(r["macro_f1"] for r in by_seed),
            paired_A2_accuracy_mean_pct=statistics.mean(r["a2_accuracy"] for r in by_seed),
            paired_A2_macro_f1_mean_pct=statistics.mean(r["a2_macro_f1"] for r in by_seed),
            paired_accuracy_delta_mean_pp=statistics.mean(r["accuracy"] - r["a2_accuracy"] for r in by_seed),
            paired_macro_f1_delta_mean_pp=statistics.mean(r["macro_f1"] - r["a2_macro_f1"] for r in by_seed)))

    PUB.mkdir(parents=True, exist_ok=True)
    outputs = {
        "OSU_CFO_ABLATION_PER_SEED_SITE.csv": per_seed,
        "OSU_CFO_ABLATION_PER_TX.csv": per_tx,
        "OSU_CFO_ABLATION_PREDICTIONS.csv": predictions,
        "OSU_CFO_ABLATION_SITE_SUMMARY.csv": location_summary,
        "OSU_CFO_ABLATION_SUMMARY.csv": overall,
    }
    for filename, rows in outputs.items():
        write_csv(PUB / filename, rows)
    seal = dict(status="PASS", evaluated_at=now(), registration_sha256=sha(REGISTRATION),
                fit_seal_sha256=sha(FIT_SEAL), target_freeze_sha256=sha(BUNDLE / "S50_PACKET_FREEZE.json"),
                target_locations={site: target_manifest[site]["sha256"] for site in SITES},
                target_ledger_sha256={site: sha(BUNDLE / target_manifest[site]["ledger"]) for site in SITES},
                prediction_rows=len(predictions), fit_count=6, main_table_modified=False,
                target_selection_or_tuning=False,
                files_sha256={name: sha(PUB / name) for name in outputs})
    write_json_atomic(EVAL_SEAL, seal)
    print("OSU no-CFO evaluation sealed; main table unchanged", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register-only", action="store_true")
    parser.add_argument("--fit-only", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if args.register_only:
        spec = register()
        print("Registered", len(spec["jobs"]), "OSU no-CFO fits")
        return
    if args.evaluate_only:
        evaluate()
        return
    if args.fit_only:
        fit_all()
        return
    register()
    fit_all()
    evaluate()


if __name__ == "__main__":
    main()
