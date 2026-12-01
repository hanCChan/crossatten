"""S49 provenance and source-only IQ audit. This module imports no classifier."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE_URL = (
    "https://research.engr.oregonstate.edu/hamdaoui/RFFP-dataset/LoRa-Dataset/"
    "Diff_Receivers_Setup/Diff_Receivers_Setup_Outdoor_DiffTx/"
)
DETECTOR = ROOT / "07-wifi-osu/07-4-osu-detect.py"
PHYSICS = ROOT / "research/s45b_physics_protocol/physics.py"
FS = 1_000_000
SAMPLES = 20 * FS
BYTES = 8 * SAMPLES
CROP = 8192
GUARD = 4 * 1024
ROLES = {
    "train": (0, 10 * FS),
    "validation": (10_500_000, 14 * FS),
    "target": (15 * FS, 20 * FS),
}
RECORDS = [(rx, tx) for rx in ("RX1", "RX2") for tx in range(1, 26)]
SOURCE_ROLES = ("train", "validation")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8", newline="\n")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(path, rows):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def files(raw_root, rx, tx):
    stem = f"Device{tx}_IQ"
    return raw_root / rx / f"{stem}.dat", raw_root / rx / f"{stem}.sigmf-meta"


def aria_list(root, path, only_missing=False):
    entries = []
    for suffix in (1, 0):
        for rx, tx in RECORDS:
            file = files(root, rx, tx)[suffix]
            file.parent.mkdir(parents=True, exist_ok=True)
            if only_missing and file.exists() and not file.with_suffix(file.suffix + ".aria2").exists():
                if suffix == 1 or file.stat().st_size == BYTES:
                    continue
            entries.extend((BASE_URL + rx + "/" + file.name,
                            f"  dir={file.parent.as_posix()}", f"  out={file.name}"))
    path.write_text("\n".join(entries) + "\n" if entries else "", encoding="ascii", newline="\n")


def metadata(raw_root):
    rows = []
    for rx, tx in RECORDS:
        raw, meta = files(raw_root, rx, tx)
        document = read_json(meta)
        info = document["_metadata"]
        header = info["global"]
        cap, = info["captures"]
        ann, = info["annotations"]
        transmitter = ann["wines:transmitter"]
        receiver = ann["wines:reciever"]
        identifier = transmitter["ID"]
        desc = header["core:description"]
        explicit_rx = re.search(r"receiver ([12]) data", desc)
        declared_path = document.get("data_file", "")
        checks = [
            str(identifier["Transmitter ID"]) == str(tx),
            header["core:datatype"] == "cf32",
            header["core:sample_rate"] == "1 MS/s",
            cap["frequency"] == "915 MHz",
            cap["core:sample_start"] == ann["core:sample_start"] == 0,
            ann["core:sample_count"] == SAMPLES,
            "B210" in receiver["model"],
            "capture two different signals" in desc,
            explicit_rx is None or explicit_rx[1] == rx[-1],
            cap["core:date"] == "2022-04-27",
        ]
        if not all(checks):
            raise ValueError(f"Metadata contradiction for {rx}/TX{tx}: {checks}")
        rows.append({
            "rx": rx, "tx": tx, "tx_model": transmitter["model"], "rx_model": receiver["model"],
            "capture_date": cap["core:date"], "center_hz": 915_000_000, "sample_rate_hz": FS,
            "capture_samples": SAMPLES, "metadata_datatype": "cf32",
            "record_transmission_id": identifier["Transmission ID"],
            "rx_folder_in_declared_path": f"/{rx}/" in declared_path,
            "explicit_rx_in_description": explicit_rx[1] if explicit_rx else "",
            "absolute_time_provided": bool(cap.get("core:time") or cap.get("core:datetime")),
            "packet_event_id_provided": False, "separate_signal_statement": True,
            "metadata_url": BASE_URL + rx + "/" + meta.name,
            "metadata_bytes": meta.stat().st_size, "metadata_sha256": sha(meta),
            "raw_url": BASE_URL + rx + "/" + raw.name, "raw_expected_bytes": BYTES,
        })
    for i in range(25):
        if rows[i]["tx_model"] != rows[i+25]["tx_model"]:
            raise ValueError(f"TX hardware model mismatch at label {i+1}")
    return rows


def finished(raw):
    return raw.is_file() and raw.stat().st_size == BYTES and not raw.with_suffix(".dat.aria2").exists()


def source_block(raw, role):
    if role not in SOURCE_ROLES:
        raise PermissionError("Source audit cannot decode target IQ")
    start, stop = ROLES[role]
    with raw.open("rb") as stream:
        stream.seek(start * 8)
        buf = stream.read((stop - start) * 8)
    if len(buf) != (stop - start) * 8:
        raise IOError(f"Incomplete {role} block for {raw.name}")
    x = np.frombuffer(buf, dtype="<c8")
    if not np.isfinite(x).all():
        raise ValueError(f"Nonfinite {role} IQ in {raw.name}")
    return x, start, {
        "role": role, "start_sample": start, "stop_exclusive": stop,
        "complex_samples": len(x), "block_sha256": hashlib.sha256(buf).hexdigest(),
    }


def candidates(detector, x, offset):
    """Historical detector settings, with the entire SFD guard kept inside each role."""
    chunk = 2_000_000
    accepted, rejected = [], []
    for left in range(0, len(x), chunk):
        stop = min(len(x), left + chunk + 6 * detector.SAMPLES + CROP)
        hits, misses = detector.detect(x[left:stop], offset + left)
        accepted.extend(hit for hit in hits if hit["start"] < offset + left + chunk)
        rejected.extend(miss for miss in misses if miss["coarse_start"] < offset + left + chunk)
    kept = []
    for hit in sorted(accepted, key=lambda row: row["start"]):
        if kept and hit["start"] - kept[-1]["start"] < 16_384:
            rejected.append({"coarse_start": hit["start"], "reason": "duplicate within 16384 samples"})
            continue
        if not offset <= hit["start"] < hit["start"] + CROP + GUARD <= offset + len(x):
            raise RuntimeError("Candidate guard escaped the source block")
        kept.append(hit)
    return kept, rejected


def one_record(raw_root, scratch, item, detector, physics, protocol_key):
    rx, tx = item["rx"], item["tx"]
    raw, _ = files(raw_root, rx, tx)
    if not finished(raw):
        return None
    ticket = scratch / f"{rx}_TX{tx:02}.json"
    if ticket.is_file():
        old = read_json(ticket)
        if (old["pipeline_hashes"] == protocol_key and old["file_stat_mtime_ns"] == raw.stat().st_mtime_ns
                and old["metadata_sha256"] == item["metadata_sha256"]):
            return old
    digest = sha(raw)  # Bytes only. Target samples are never interpreted here.
    packets, rejected, diagnostics, access = [], [], [], []
    for role in SOURCE_ROLES:
        x, offset, row = source_block(raw, role)
        access.append({"rx": rx, "tx": tx, **row})
        hits, misses = candidates(detector, x, offset)
        for hit in hits:
            start = hit["start"]
            packets.append({
                "rx": rx, "tx": tx, "role": role, "start_sample": start,
                "crop_stop_exclusive": start + CROP, "guard_stop_exclusive": start + CROP + GUARD,
                "coherence": hit["coherence"], "up_tone": hit["up_tone"],
                "tone_spread": hit["tone_spread"], "down_tone": hit["down_tone"], "raw_sha256": digest,
            })
        rejected.extend({"rx": rx, "tx": tx, "role": role, **r} for r in misses)
        for hit in hits[:3]:
            local = hit["start"] - offset
            if local + 13 * 1024 <= len(x):
                context = x[local:local+13*1024].astype(np.complex128)
                tone_scores = {
                    bw: float(np.median([detector.spectral_tone(
                        context[k*1024:(k+1)*1024], 1, bw/FS)[0] for k in range(1, 8)]))
                    for bw in (62_500,125_000,250_000)
                }
                diagnostics.append({
                    "rx": rx, "tx": tx, "role": role, "start_sample": hit["start"],
                    "energy_in_125khz_fraction": physics.retained_energy(context[:CROP]),
                    "up_tone_bw_62khz5_sf6": tone_scores[62_500],
                    "up_tone_bw_125khz_sf7": tone_scores[125_000],
                    "up_tone_bw_250khz_sf8": tone_scores[250_000],
                    "nominal_bw_wins_fixed_period_sweep": max(tone_scores, key=tone_scores.get) == 125_000,
                    **physics.joint_estimate(context),
                })
    result = {
        "rx": rx, "tx": tx, "pipeline_hashes": protocol_key, "raw_bytes": raw.stat().st_size,
        "raw_sha256": digest, "metadata_sha256": item["metadata_sha256"],
        "file_stat_mtime_ns": raw.stat().st_mtime_ns, "packets": packets,
        "rejections": rejected, "source_access": access, "diagnostics": diagnostics,
    }
    write_json(ticket, result)
    print(f"{rx}/TX{tx:02}: {len(packets)} source packets, SHA-256 recorded", flush=True)
    return result


def source_audit(raw_root, output, scratch, workers):
    all_meta = metadata(raw_root)
    write_csv(output / "S49_SIGMF_METADATA.csv", all_meta)
    detector = module("s49_historical_detector", DETECTOR)
    physics = module("s49_physics", PHYSICS)
    key = {str(p.relative_to(ROOT).as_posix()): sha(p) for p in (Path(__file__), DETECTOR, PHYSICS)}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(lambda row: one_record(raw_root, scratch, row, detector, physics, key), all_meta))
    records = [row for row in records if row is not None]
    reference = read_json(ROOT / "07-wifi-osu/osu_data_manifest.json")["records"]
    historical_hashes = {row["raw_sha256"] for row in reference}
    duplicates_old = [f"{r['rx']}/{r['tx']}" for r in records if r["raw_sha256"] in historical_hashes]
    unique = len({row["raw_sha256"] for row in records})
    lookup = {(r["rx"], r["tx"]): r for r in records}
    download = []
    for item in all_meta:
        r = lookup.get((item["rx"], item["tx"]))
        download.append({**item, "raw_bytes": r["raw_bytes"] if r else "",
                         "raw_sha256": r["raw_sha256"] if r else "", "complete": r is not None})
    write_csv(output / "S49_DOWNLOAD_MANIFEST.csv", download)
    if records:
        counts = []
        for entry in records:
            for role in SOURCE_ROLES:
                stats = [d for d in entry["diagnostics"] if d["role"] == role]
                counts.append(dict(rx=entry["rx"], tx=entry["tx"], role=role,
                    accepted=sum(r["role"] == role for r in entry["packets"]),
                    candidate_rejections=sum(r["role"] == role for r in entry["rejections"]),
                    physical_probes=len(stats),
                    shape_passes=sum(r["physical_shape_gate"] for r in stats),
                    nominal_bw_passes=sum(r["nominal_bw_wins_fixed_period_sweep"] for r in stats),
                    cfo_consistency_passes=sum(r["diagnostic_gate"] for r in stats)))
        files_by_key = {"S49_SOURCE_PACKETS.csv":"packets","S49_SOURCE_REJECTIONS.csv":"rejections",
                        "S49_SOURCE_ACCESS.csv":"source_access","S49_SOURCE_PHYSICS.csv":"diagnostics"}
        for name, field in files_by_key.items():
            rows = [row for entry in records for row in entry[field]]
            if rows:
                write_csv(output / name, rows)
        write_csv(output / "S49_SOURCE_COUNTS.csv", counts)
    else:
        counts = []
    result = {
        "status": "ALL_RAW_RECORDS_AUDITED" if len(records) == 50 else "PARTIAL_RAW_AUDIT",
        "metadata_records": len(all_meta), "raw_records_complete": len(records),
        "raw_bytes_complete": sum(r["raw_bytes"] for r in records), "unique_raw_hashes": unique,
        "raw_hash_duplicates_in_s07": duplicates_old, "file_hash_method": "SHA-256 of server response bytes",
        "target_numeric_iq_reads": 0, "scientific_model_inferences": 0, "formal_fits": 0,
        "code_sha256": key, "source_split_samples": ROLES, "counts": counts,
        "source_accepted_total": sum(r["accepted"] for r in counts),
        "source_count_failures_under_inherited_plan": [
            r for r in counts if r["accepted"] < {"train":12,"validation":6}[r["role"]]],
    }
    write_json(output / "S49_SOURCE_AUDIT.json", result)
    print(f"{len(records)}/50 IQ records verified, source accepted={result['source_accepted_total']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--make-download-list", action="store_true")
    args = parser.parse_args()
    args.execution.mkdir(parents=True, exist_ok=True)
    raw_root = args.execution.resolve() / "outdoor_diff_tx"
    if args.make_download_list:
        aria_list(raw_root, args.execution / "download.txt", only_missing=True)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    scratch = args.execution / "source_record_audit"
    scratch.mkdir(exist_ok=True)
    source_audit(raw_root, args.output, scratch, args.workers)


if __name__ == "__main__":
    main()
