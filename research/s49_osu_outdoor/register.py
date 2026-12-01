"""Prepare the S49 registration, budget, and scoped exposure record."""
from __future__ import annotations

import argparse
from collections import defaultdict
import math
from pathlib import Path
import subprocess

from audit import BASE_URL, FS, HERE, ROOT, ROLES, read_json, sha, write_json

POWER = ("HStem-MHA", "CM-LP-FR-MHA", "Long-Patch-MHA", "Shen-CE-common-band")
PAPER = "14ce3bd08a7bf84317831ea7a1b32bfdba0c1e7c"
PUBLISHED = "https://arxiv.org/abs/2201.02213"
HISTORY_TERMS = (
    r"Outdoor[ _/-]+Diff[ _-]*Tx|diff[ _-]*tx[ _/-]+outdoor|"
    r"2022[/-]04[/-]27.{0,60}(LoRa|B210|OSU|sigmf)|"
    r"(LoRa|B210|OSU|sigmf).{0,60}2022[/-]04[/-]27"
)


def command(args, cwd, allowed=(0,)):
    res = subprocess.run(args, cwd=cwd, capture_output=True, encoding="utf-8", errors="replace")
    if res.returncode not in allowed:
        raise RuntimeError(f"{args[0]} exited {res.returncode}: {res.stderr}")
    return [line.strip() for line in res.stdout.splitlines() if line.strip()]


def exposure(paper2, llm4rf, output):
    git_files = command(["git", "grep", "-il", "-E", HISTORY_TERMS, PAPER, "--",
                         "research", "07-wifi-osu", "publication/tifs_hstem"], ROOT, (0,1))
    graph = command(["git", "log", "--all", "--format=%H", "-i", "-G", HISTORY_TERMS, "--",
                     "research", "07-wifi-osu", "24-lora-external-audit", "publication/tifs_hstem",
                     ":(exclude)research/s49_osu_outdoor/**"],
                    ROOT, (0,1))
    checked = []
    for root in (paper2, llm4rf):
        if not root.exists():
            checked.append({"root": root.as_posix(), "available": False})
            continue
        scopes = [name for name in ("scripts","inventory","outputs","data","external","src","legacy")
                  if (root / name).is_dir()]
        patterns = ["-g", "*.md", "-g", "*.json", "-g", "*.jsonl", "-g", "*.csv", "-g", "*.py",
                    "-g", "*.txt", "-g", "!**/.git/**"]
        available = command(["rg", "--files", *patterns, *scopes], root, (0,1)) if scopes else []
        matches = command(["rg", "-il", HISTORY_TERMS, *patterns, *scopes], root, (0,1)) if scopes else []
        matches = [m.replace("\\","/") for m in matches]
        checked.append({"root": root.as_posix(), "available": True, "scopes": scopes,
                        "searchable_text_count": len(available), "text_path_hits": matches})
    hits = bool(git_files or graph or any(row.get("text_path_hits") for row in checked))
    review = {
        "status": "REVIEW_MATCHES" if hits else "NO_OUTDOOR_DIFFTX_HIT_IN_AUDITED_RECORDS",
        "pattern": HISTORY_TERMS, "frozen_manuscript_commit": PAPER,
        "frozen_branch_matching_paths": git_files, "history_matching_commits": graph,
        "local_scopes": checked,
        "known_historical_receiver_subset": "Indoor_SameTx (S07 and D:/paper2)",
        "scope": "Project text, registrations and result records available within the enumerated paths. "
                 "A clean search does not prove global non-exposure. Prior S49 directory/metadata checks are logged.",
        "blind_dataset_claim": False,
    }
    write_json(output / "S49_HISTORICAL_EXPOSURE.json", review)
    return review


def make_registration(output):
    sources = read_json(output / "S49_SOURCE_AUDIT.json")
    history = read_json(output / "S49_HISTORICAL_EXPOSURE.json")
    models = read_json(output / "S49_MODEL_GATE.json")
    arm_sizes = {arm: models["model_specs"][arm]["parameters"] for arm in POWER}
    bounds = {k:[n/FS for n in span] for k,span in ROLES.items()}
    complete = sources["raw_records_complete"] == 50
    counts = defaultdict(dict)
    for row in sources["counts"]:
        counts[row["rx"],row["role"]][row["tx"]] = row["accepted"]
    support = [r for r in sources["counts"] if not r["shape_passes"] or not r["nominal_bw_passes"]]
    identity = (complete and sources["unique_raw_hashes"] == 50 and
                not sources["raw_hash_duplicates_in_s07"])
    counts_ok = complete and not sources["source_count_failures_under_inherited_plan"]
    exposure_ok = history["status"] == "NO_OUTDOOR_DIFFTX_HIT_IN_AUDITED_RECORDS"
    ready = bool(counts_ok and identity and not support and exposure_ok)
    jobs = []
    for case in models["paired_initialization"]:
        for arm in POWER:
            group = counts[case["source"], "train"]
            n = sum(group.values()) if len(group) == 25 else None
            updates = 200 * math.ceil(n/64) if n is not None else None
            jobs.append({**case, "model": arm, "parameters": arm_sizes[arm],
                         "source_train_packets": n, "optimizer_updates": updates})
    completed = [j["optimizer_updates"] for j in jobs]
    total_steps = sum(completed) if None not in completed else None
    registration = {
        "status": "READY_FOR_AUTHOR_REVIEW" if ready else "DRAFT_GATES_UNRESOLVED",
        "author_confirmed": False, "formal_training_authorized": False,
        "paper_anchor": PAPER, "dataset": "OSU Outdoor_DiffTx", "dataset_root_url": BASE_URL,
        "dataset_paper": PUBLISHED, "head_classes": 25, "label_mapping": "official TX ID minus 1",
        "seeds": [5101,5102,5103], "jobs": jobs, "max_fits": 24,
        "source_recipe": {"decoder":"little-endian cf32", "sample_rate_hz":FS,
            "expected_nominal_bw_hz":125_000, "expected_sf":7,
            "windows_seconds":bounds, "source_train_val_origin":"source RX only",
            "detector":"fixed inherited S07 eight-chirp and SFD-guarded one-crop detector",
            "common_band_half_hz":62_500, "cfo_correction":"none",
            "band_access":"one RMS and common in-band mask before method-specific views/CIS",
            "source_class_weights":"N/(25*n_y) per example; fixed mean weighted CE",
            "optim":"AdamW", "lr":.001, "weight_decay":.0005, "epochs":200, "batch":64,
            "drop_last":False, "schedule":"five-epoch linear warmup then the inherited S26 per-update cosine schedule",
            "source_awgn_db":[0,50], "selection":"minimum clean TX-equal source validation CE, ties keep earlier epoch"},
        "evaluation": {
            "protected_suffix":"[15,20) s on both receivers until all 24 fits are sealed",
            "guard":"entire 8192-sample crop plus 4096-sample SFD detector context within each role",
            "manifest":"same detected and accepted target packets for all model arms; fixed detector applied after the seal",
            "target_coverage":"report per-TX detection counts and refusals; below 8 per TX flags low coverage. "
                              "A missing class makes the complete 25-class target comparison unavailable in that direction. "
                              "No result-selected exclusions.",
            "primary":"TX-equal accuracy and HStem minus CM-LP-FR in pp",
            "secondary":["HStem minus Long-Patch", "HStem minus Shen-CE-common-band", "packet-equal accuracy",
                         "25-class macro-F1 (zero denominator = zero)", "per-TX recall and confusion",
                         "per-fit and per-direction paired gains", "minimum direction"],
            "inference_scope":"two B210s and separate acquisition records; neither packets nor seeds are independent RXs",
            "freeze_and_seal":"lock protocol and source manifest before training; seal source histories and all 24 "
                              "checkpoints before opening the protected target suffix",
        },
        "computed_budget": {"total_optimizer_updates": total_steps, "formal_fits_executed":0,
                            "optimizer_updates_executed":0, "exact_wall_time_claim":False,
                            "estimate_only_if_gates_unresolved": not ready},
        "gates": {
            "public_same_labels_same_tx_model": True,
            "physical_id_basis":"Official IDs and matching Pycom board models; no physical serial numbers in SigMF.",
            "separate_events_basis":"All 50 OSU metadata records describe capture of two different signals. "
                                    "Same acquisition date; no absolute packet event identifiers recorded.",
            "raw_integrity_and_disjoint_from_s07": identity,
            "source_counts_inherited_plan_pass": counts_ok,
            "each_tx_source_block_has_nominal_shape_evidence": complete and not support,
            "source_count_failures": sources["source_count_failures_under_inherited_plan"],
            "prior_exposure_search_clear_in_checked_scopes": exposure_ok,
            "all_models_synthetic_interface_verified":True,
            "formal_runner_resume_smoke": "future execution-stage prerequisite; no optimizer launched in this audit",
        },
        "bound_inputs_sha256": {file:sha(output/file) for file in (
            "S49_DOWNLOAD_MANIFEST.csv", "S49_SOURCE_AUDIT.json", "S49_HISTORICAL_EXPOSURE.json",
            "S49_MODEL_GATE.json")},
        "training_initialization_code_sha256": models["code_sha256"],
        "related_frozen_recipe": {
            name:sha(ROOT/name) for name in (
                "research/s47_independent_lora/registration.s46b-amendment.draft.json",
                "26-long-patch-control/s26_training.py",
                "research/s46b_compute_matched_fr/cm_lp_fr.py",
                "research/hstem_evidence_round3/s47_common_band.py",
            )
        },
        "phase2_frozen_prototypes": "optional; deferred, with no effect on formal dataset or training decision",
        "stop_before_training":True,
    }
    if sources["source_accepted_total"] > 0 and (output/"S49_SOURCE_PACKETS.csv").exists():
        registration["bound_inputs_sha256"]["S49_SOURCE_PACKETS.csv"] = sha(output/"S49_SOURCE_PACKETS.csv")
    write_json(output/"S49_REGISTRATION.draft.json", registration)
    print(f"{registration['status']}: {len(jobs)} registered candidate fits, {total_steps} planned updates, 0 executed.",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--paper2", type=Path, required=True)
    parser.add_argument("--llm4rf", type=Path, required=True)
    parser.add_argument("--exposure-only", action="store_true")
    args = parser.parse_args()
    exposure(args.paper2, args.llm4rf, args.output)
    if not args.exposure_only:
        make_registration(args.output)


if __name__ == "__main__":
    main()
