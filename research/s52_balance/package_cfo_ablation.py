"""Package sealed supplemental weights and evidence, excluding raw IQ and resume states."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PUB = HERE / "results"
EXEC = Path("D:/crossatten/.execution-s66-osu-cfo")
PARENT = Path("D:/crossatten/.execution-s51/final")
OUTPUT = Path("D:/crossatten/outputs/OSU_A2_NO_CFO_MECHANISM_20261209.zip")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    verification = json.loads((PUB / "OSU_CFO_ABLATION_VERIFICATION.json").read_text(encoding="utf-8"))
    assert verification["status"] == "PASS" and verification["complete_fits"] == 6
    registration = json.loads((PUB / "OSU_CFO_ABLATION_REGISTRATION.json").read_text(encoding="utf-8"))
    files = {}

    def add(path, member):
        assert path.is_file(), path
        assert member not in files and not member.endswith("resume.pt")
        files[member] = path

    for name in ("osu_cfo_ablation.py", "report_cfo_ablation.py", "package_cfo_ablation.py", "publish_cfo_archive.py", "finalize_cfo_ablation.py"):
        add(HERE / name, "source/" + name)
    for path in sorted(PUB.glob("OSU_CFO_ABLATION*")):
        if path.is_file() and "ARCHIVE" not in path.name and "GITHUB" not in path.name:
            add(path, "results/" + path.name)
    for job in registration["jobs"]:
        for filename in ("model.pt", "config.json", "history.csv", "result.json"):
            add(EXEC / "runs" / job["id"] / filename, "no_cfo_fits/" + job["id"] + "/" + filename)
            parent_id = f"{job['arm']}__{job['seed_label']}"
            add(PARENT / parent_id / filename, "paired_A2_fits/" + parent_id + "/" + filename)
    add(PARENT / "S51_C_CHECKPOINT_SEAL.json", "parent/S51_C_CHECKPOINT_SEAL.json")
    for name in ("S51_C_PREDICTIONS.csv", "S51_C_SITE_PER_SEED.csv", "S51_C_TX_PER_SEED.csv"):
        add(ROOT / "research/s51_physics/results/final" / name, "parent/" + name)
    for name in ("train_final.py", "physical.py", "cohort.py"):
        add(ROOT / "research/s51_physics" / name, "source/parent_s51/" + name)
    add(ROOT / "research/s50_osu_ma/run_experiment.py", "source/parent_s50/run_experiment.py")
    for name in ("S50_PACKET_FREEZE.json", "S50_REGISTRATION.json"):
        add(Path("D:/crossatten/.execution-s50/frozen") / name, "parent/" + name)
    for name in ("recovery.stdout.log", "recovery.stderr.log", "RECOVERY_STATUS.json", "resume_registered.py"):
        add(EXEC / name, "recovery/" + name)
    add(EXEC / "RECOVERY_EVENTS.json", "recovery/RECOVERY_EVENTS.json")
    for path in sorted((EXEC / "recovery_sessions").rglob("*")):
        if path.is_file():
            add(path, "recovery/previous_sessions/" + path.relative_to(EXEC / "recovery_sessions").as_posix())
    inventory = {member: dict(bytes=path.stat().st_size, sha256=sha(path)) for member, path in sorted(files.items())}
    manifest = dict(status="PASS", no_cfo_fits=6, paired_A2_fits=6,
                    raw_IQ_included=False, optimizer_resume_states_included=False, files=inventory)
    manifest_data = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr("MANIFEST.json", manifest_data)
        for member, path in sorted(files.items()):
            archive.write(path, member)
    with zipfile.ZipFile(temporary) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(inventory) + 1
        assert not any(name.endswith((".npz", "resume.pt")) for name in archive.namelist())
        for member, entry in inventory.items():
            data = archive.read(member)
            assert len(data) == entry["bytes"] and hashlib.sha256(data).hexdigest() == entry["sha256"]
    temporary.replace(OUTPUT)
    digest = sha(OUTPUT)
    OUTPUT.with_suffix(".zip.sha256").write_text(digest + "  " + OUTPUT.name + "\n", encoding="utf-8", newline="\n")
    evidence = dict(status="LOCAL_ARCHIVE_VERIFIED", archive_name=OUTPUT.name, local_path=str(OUTPUT),
                    bytes=OUTPUT.stat().st_size, sha256=digest, members=len(inventory) + 1,
                    no_cfo_fits=6, paired_A2_fits=6, raw_IQ_included=False,
                    optimizer_resume_states_included=False, zip_crc_and_member_hashes_verified=True)
    (PUB / "OSU_CFO_ABLATION_ARCHIVE.json").write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(evidence, ensure_ascii=False))


if __name__ == "__main__":
    main()
