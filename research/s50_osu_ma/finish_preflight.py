"""Acquire only missing S50 indoor recordings and finish the author-review freeze."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from audit_packets import HERE, SOURCES, audit
from prepare_cohort import BASE_URL, TRAIN, TXS, VALIDATION, index_packets, prepare
from sync_packets import run as synchronize

RAW_BYTES = 160_000_000


def record(day, tx, number):
    return Path(SOURCES,f"Day{day}",f"Device{tx}",f"IQ_{number}.dat")


def initial_paths():
    return [record(day,tx,2) for day in range(1,5) for tx in TXS if (day,tx)!=(2,9)] + [
        record(5,5,2),record(5,9,2),record(1,9,3)]


def file_ready(path):
    return (path.is_file() and path.stat().st_size==RAW_BYTES
            and not path.with_suffix(path.suffix+".aria2").exists())


def download_metadata(execution, path):
    rel = path.with_suffix(".sigmf-meta")
    target = execution/"official_metadata"/rel
    if target.is_file():
        return path
    target.parent.mkdir(parents=True,exist_ok=True)
    for attempt in range(3):
        try:
            with urlopen(BASE_URL+rel.as_posix(),timeout=25) as response:
                body = response.read()
            temp = target.with_suffix(".tmp")
            temp.write_bytes(body)
            temp.replace(target)
            return path
        except HTTPError as err:
            if err.code in (403,404):
                print(f"Official sidecar unavailable: {path.as_posix()} ({err.code})",flush=True)
                return None
            if attempt == 2:
                raise
        except (TimeoutError,URLError):
            if attempt == 2:
                raise


def fetch(paths, raw, execution, supplemental, suffix):
    paths = [path for path in paths if not (raw/path).is_file()]
    with ThreadPoolExecutor(max_workers=6) as pool:
        available = list(pool.map(lambda p:download_metadata(execution,p),paths))
    items = [path for path in available if path is not None and not file_ready(supplemental/path)]
    if not items:
        return
    aria_file = execution/f"download_{suffix}.txt"
    lines = []
    for path in items:
        folder = supplemental/path.parent
        folder.mkdir(parents=True,exist_ok=True)
        lines.extend((BASE_URL+path.as_posix(),f"  dir={folder.as_posix()}",f"  out={path.name}"))
    aria_file.write_text("\n".join(lines)+"\n",encoding="ascii")
    subprocess.run(["aria2c",f"--input-file={aria_file}","--max-concurrent-downloads=10",
                    "--max-connection-per-server=4","--split=4","--min-split-size=10M","--continue=true",
                    "--auto-file-renaming=false","--allow-overwrite=false","--file-allocation=none",
                    "--max-tries=6","--retry-wait=4","--timeout=40","--connect-timeout=15",
                    "--console-log-level=warn","--summary-interval=30","--download-result=hide",
                    f"--log={execution/f'download_{suffix}.log'}","--log-level=notice"],check=True)
    if any(not file_ready(supplemental/path) for path in items):
        raise IOError("One or more downloaded OSU recordings are incomplete")


def coverage(raw, supplemental, execution, output):
    audit(raw,supplemental,execution,output,workers=6)
    synchronize(raw,supplemental,execution,output,output,workers=6)
    return index_packets(output,output)[-1]


def preflight(raw, execution, output, no_fetch):
    raw, execution, output = raw.resolve(), execution.resolve(), output.resolve()
    supplemental = execution/"indoor_supplement"
    if not no_fetch:
        # These are metadata files only; the existing three location IQ cohorts are reused.
        locations = [Path("Diff_Locations_Setup",f"Location{location}",f"IQ_{tx}.dat")
                     for location in (1,2,3) for tx in TXS]
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda p:download_metadata(execution,p),
                          (p for p in locations if not (raw/p.with_suffix(".sigmf-meta")).is_file())))
        fetch(initial_paths(),raw,execution,supplemental,"initial")
    result = coverage(raw,supplemental,execution,output)
    if not no_fetch:
        initial = set(initial_paths())
        available = [record(day,tx,num) for num in range(2,11) for day in range(1,6) for tx in TXS
                     if (day,tx)!=(2,9) and record(day,tx,num) not in initial]
        remaining = {r["tx"] for r in result if r["eligible_source"]<TRAIN+VALIDATION}
        while remaining:
            candidates = []
            for tx in sorted(remaining):
                item = next((path for path in available if path.parent.name==f"Device{tx}"
                             and not file_ready(supplemental/path)),None)
                if item is None:
                    raise ValueError(f"Published indoor recordings exhausted for Device{tx}")
                candidates.append(item)
            fetch(candidates,raw,execution,supplemental,"extra_"+str(candidates[0].parent.parent.name)+"_"+candidates[0].stem)
            remaining_paths = set(candidates)
            available = [path for path in available if path not in remaining_paths]
            result = coverage(raw,supplemental,execution,output)
            remaining = {r["tx"] for r in result if r["eligible_source"]<TRAIN+VALIDATION}
    prepare(output,output,raw,supplemental,execution,output)
    subprocess.run([sys.executable,str(HERE/"run_experiment.py"),"register","--bundle",str(output)],check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw",type=Path,required=True)
    cli.add_argument("--execution",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--no-fetch",action="store_true")
    preflight(**vars(cli.parse_args()))
