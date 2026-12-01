"""Source-only secondary diagnostics for records lacking usable LoRa windows."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from audit import DETECTOR, FS, HERE, PHYSICS, ROLES, SOURCE_ROLES, files, module, read_json, sha, write_json

LIMIT = 2 * FS


def inspect(raw, role, detector, physics):
    if role not in SOURCE_ROLES:
        raise PermissionError("Diagnostics are restricted to source roles")
    offset, bound = ROLES[role]
    length = min(LIMIT, bound-offset)
    with raw.open("rb") as stream:
        stream.seek(offset*8)
        buf = stream.read(length*8)
    if len(buf) != length*8:
        raise IOError("Incomplete two-second source prefix")
    x = np.frombuffer(buf, dtype="<c8")
    probes = {}
    for name, y in (("native", x), ("conjugated", x.conj()), ("mean_removed",x-x.mean())):
        hits, misses = detector.detect(y)
        probes[name] = {"accepted":len(hits), "rejected":len(misses)}
    groups, _, _ = detector.coherent_windows(x)
    chirp = physics.reference().conj()
    views = np.lib.stride_tricks.sliding_window_view(x,1024)
    dense_rows = []
    for group in groups[:7]:
        left = max(0,int(group[0])-8192)
        right = min(int(group[-1])+1024,len(x)-13*1024)
        starts = np.arange(left,right,16)
        if not len(starts):
            continue
        frames = views[starts[:,None]+1024*np.arange(8)[None,:]]
        spectra = np.abs(np.fft.fft(frames*chirp,axis=-1))**2
        ratios = spectra.max(axis=-1)/np.maximum(spectra.sum(axis=-1),1e-30)
        best = int(ratios.min(axis=-1).argmax())
        s = int(starts[best])
        tail = x[s+8192:s+12288]
        down = max(detector.spectral_tone(tail[j:j+1024],-1)[0] for j in range(0,3073,128))
        bins = spectra[best].argmax(axis=-1)
        spread = np.abs((bins-bins[0]+512)%1024-512).max()
        dense_rows.append({"coarse_start":offset+int(group[0]),"start":offset+s,
            "min_up_tone":float(ratios[best].min()),"max_shifted_down_tone":float(down),
            "up_tone_spread_bins":int(spread)})
    return {"role":role, "start_sample":offset, "stop_exclusive":offset+length,
            "two_second_prefix_probes":probes, "dense_scan_of_first_periodicity_groups":dense_rows,
            "median_iq_power":float(np.median(np.abs(x)**2)), "fs_hz":FS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, default=HERE)
    args = parser.parse_args()
    src = read_json(args.audit_output/"S49_SOURCE_AUDIT.json")
    bad = sorted({(r["rx"],r["tx"],r["role"]) for r in src["source_count_failures_under_inherited_plan"]})
    detector = module("s49_missing_detector",DETECTOR)
    physics = module("s49_missing_physics",PHYSICS)
    rows = []
    for rx,tx,role in bad:
        other = "RX2" if rx == "RX1" else "RX1"
        for receiver in (rx,other):
            path, _ = files(args.execution/"outdoor_diff_tx",receiver,tx)
            rows.append({"rx":receiver,"tx":tx,"diagnostic_of":f"{rx}/TX{tx:02}",
                         **inspect(path,role,detector,physics)})
    report = {"status":"SOURCE_DIAGNOSTICS_ONLY", "target_iq_reads":0,
              "code_sha256":sha(Path(__file__)), "rows":rows,
              "policy":"Boundary grid, conjugation and mean removal are diagnostic only. "
                       "They do not alter the common detector or authorize class exclusion."}
    write_json(args.audit_output/"S49_LOW_COVERAGE_DIAGNOSTICS.json",report)


if __name__ == "__main__":
    main()
