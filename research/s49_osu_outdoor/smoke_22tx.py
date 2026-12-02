"""Run isolated synthetic checks of the same loop used for formal training."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from audit import HERE, ROOT, read_json, write_json
from protocol_22tx import DIRECTIONS, GATE, MODELS, RECIPE, SEEDS, SMOKE, authorized, derive_cohort, text_hash
from train_22tx import CLASSES, build, convolution_accounting, data_seed, fit, project_dependencies, score, shared_hash, target_cohort


def interfaces():
    torch.set_num_threads(2)
    x = torch.randn(2,2,8192,generator=torch.Generator().manual_seed(492201))
    specs, pairings = {}, []
    for source,target in DIRECTIONS:
        for label in SEEDS:
            seed = data_seed(source,target,label)
            hashes = []
            for arm in MODELS:
                model = build(arm,seed)
                if arm in MODELS[:3]:
                    hashes.append(shared_hash(model))
                if arm in specs:
                    continue
                model.train()
                logits = model(x)
                if logits.shape!=(2,CLASSES) or not torch.isfinite(logits).all():
                    raise ValueError(f"Bad model shape or logits: {arm}")
                torch.nn.functional.cross_entropy(logits,torch.tensor([0,CLASSES-1])).backward()
                if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise ValueError(f"Invalid gradient: {arm}")
                info = {"parameters":sum(p.numel() for p in model.parameters()),
                        "logits_shape":list(logits.shape),"finite_gradients":True}
                if arm in MODELS[:3]:
                    layers = convolution_accounting(model.net.embedder.cnn_stem.tokenize)
                    info.update(conv_tokenizer_macs=sum(r["macs"] for r in layers), conv_layers=layers)
                specs[arm] = info
            if len(set(hashes))!=1:
                raise ValueError(f"Shared initialization mismatch: {source}/{label}")
            pairings.append({"source":source,"target":target,"seed_label":label,"data_seed":seed,
                             "shared_sha256":hashes[0]})
    if [specs[a]["conv_tokenizer_macs"] for a in MODELS[:3]] != [42_467_328,42_467_328,2_916_352]:
        raise ValueError("Unexpected convolution budget change")
    write_json(GATE,{"status":"PASS_SYNTHETIC_ONLY","class_count":CLASSES,"model_specs":specs,
                     "paired_initialization":pairings,"formal_fits":0,"scientific_inference":0})
    print("Four 22-class interfaces and six shared initializations verified.",flush=True)


def synthetic_arrays():
    rng = np.random.default_rng(49012)
    def make(labels):
        return rng.normal(0,.15,(len(labels),2,8192)).astype("float32"),np.array(labels,dtype=np.int64)
    return make([*range(CLASSES),0]),make(list(range(CLASSES)))


def worker(folder, phase):
    gate = read_json(GATE)
    arrays = synthetic_arrays()
    recipe = {**RECIPE,"batch":8,"epochs":2,"evaluation_batch":8,"snapshot_interval_updates":2}
    for arm in MODELS:
        job = {**gate["paired_initialization"][0],"id":arm,"model":arm,"updates":6,
               "train_packets":23,"validation_packets":22,"parameters":gate["model_specs"][arm]["parameters"]}
        dest = folder / ("full" if phase=="full" else "split") / arm
        expected = "PAUSED" if phase=="pause" else "COMPLETE"
        result = fit(dest,job,arrays,recipe,{"synthetic":True},pause_after=2 if phase=="pause" else None,
                     trace_all=True)
        if result!=expected:
            raise RuntimeError(f"Unexpected result for {phase}/{arm}")
        torch.cuda.empty_cache()


def equal(a,b):
    if isinstance(a,torch.Tensor):
        return torch.equal(a,b)
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def expect_denial(call):
    try:
        call()
    except PermissionError as err:
        return str(err)
    raise AssertionError("Expected the read guard to deny access")


def smoke(folder):
    folder.mkdir(parents=True,exist_ok=False)
    interfaces()
    derive_cohort()
    transcripts = {}
    for phase in ("full","pause","resume"):
        print(f"Synthetic process {phase}",flush=True)
        res = subprocess.run([sys.executable,str(Path(__file__).resolve()),"--scratch",str(folder),"--worker",phase],
                             capture_output=True,text=True,encoding="utf-8",errors="replace",
                             env={**os.environ,"PYTHONUTF8":"1"})
        transcripts[phase] = {"code":res.returncode,"stdout":res.stdout,"stderr":res.stderr}
        write_json(folder/"process_log.json",transcripts)
        if res.returncode:
            raise RuntimeError(res.stdout+res.stderr)
    evidence = []
    reference_trace = None
    for arm in MODELS:
        full, restored = [folder/branch/arm for branch in ("full","split")]
        assert (full/"history.csv").read_bytes()==(restored/"history.csv").read_bytes()
        states = [torch.load(f/"resume.pt",map_location="cpu",weights_only=True) for f in (full,restored)]
        for key in ("model","optimizer","rng","state"):
            assert equal(states[0][key],states[1][key]), (arm,key)
        selected = [torch.load(f/"model.pt",map_location="cpu",weights_only=True) for f in (full,restored)]
        assert equal(*selected)
        trace = states[0]["state"]["trace"]
        assert [t["batch_size"] for t in trace]==[8,8,7,8,8,7]
        assert [t["step"] for t in trace]==list(range(6))
        if reference_trace is None:
            reference_trace=trace
        assert trace==reference_trace
        evidence.append({"arm":arm,"updates":6,"pause_after":2,"final_tail_batch":7,
                         "equal":["source_history","selected_checkpoint","final_weights",
                                  "adamw_state","RNG","AWGN_and_permutation_trace"]})

    denied = {
        "without_authorization":expect_denial(lambda:authorized(folder/"nothing")),
        "target_before_seal":expect_denial(lambda:target_cohort(folder,folder/"nothing",{},{})),
    }
    ids = list(range(1,CLASSES+1))
    target = score(torch.eye(CLASSES)[:CLASSES-1],np.arange(CLASSES-1),ids,8)
    assert target["missing_tx"]==[CLASSES] and target["tx_equal_accuracy"] is None and target["macro_f1"] is None
    assert target["packet_accuracy"]==1.
    logits = torch.eye(CLASSES)
    logits[-1]=torch.nan
    target = score(logits,np.arange(CLASSES),ids,8)
    assert target["nonfinite_predictions_counted_wrong"]==1
    assert target["tx_equal_accuracy"]==(CLASSES-1)/CLASSES
    assert all(r["low_coverage"] for r in target["per_tx"])
    paths = project_dependencies() | {Path(__file__).resolve(), HERE/"train_22tx.py",HERE/"protocol_22tx.py"}
    write_json(SMOKE,{"status":"PASS_SYNTHETIC_ONLY","formal_fits":0,"scientific_iq_reads":0,
                      "torch":str(torch.__version__),"gpu":torch.cuda.get_device_name(),
                      "resume_parity":evidence,"source_trace_equal_across_all_arms":True,
                      "access_denials":denied,"missing_and_nonfinite_evaluation_checks":True,
                      "code_sha256":{p.relative_to(ROOT).as_posix():text_hash(p) for p in sorted(paths)}})
    print("Four exact synthetic CUDA resume checks passed.",flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scratch",type=Path,required=True)
    ap.add_argument("--worker",choices=("full","pause","resume"))
    args = ap.parse_args()
    if args.worker:
        worker(args.scratch.resolve(),args.worker)
    else:
        smoke(args.scratch.resolve())
