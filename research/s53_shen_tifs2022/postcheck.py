"""Verify frozen predictions and audit sealed-model convergence, CFO and costs."""
from active_protocol import *
from evaluate_active import scores
from physical import rotate
from run_experiment import convolution_accounting
import csv
import copy
from time import perf_counter_ns

OUT=HERE/"analysis"


def read_csv(path):
    with Path(path).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def verify_predictions(plan):
    seal=json.loads((HERE/"results/S53_EVALUATION_SEAL.json").read_text(encoding="utf-8"))
    assert seal["provenance"]==dict(**active_provenance(),checkpoint_seal_sha256=digest(ACTIVE_SEAL))
    assert seal["methods"]==8 and len(seal["predictions"])==240
    for name,expected in seal["metrics_sha256"].items():
        assert digest(HERE/"results"/name)==expected,name
    index={(r["method"],int(r["seed"]),r["scenario"]):r for r in read_csv(HERE/"results/S53_SCENE_METRICS.csv")}
    confusion={(r["method"],int(r["seed"]),r["scenario"],int(r["true_tx"])-31,int(r["predicted_tx"])-31):int(r["count"])
               for r in read_csv(HERE/"results/S53_CONFUSION.csv")}
    freeze=json.loads((PUB/"S53_DATA_FREEZE.json").read_text(encoding="utf-8"))
    labels={}
    for s in SCENARIOS:
        item=freeze["arrays"][s["id"]]
        assert digest(item["path"])==item["sha256"]
        assert digest(PUB/item["ledger"])==item["ledger_sha256"]
        with np.load(item["path"],allow_pickle=False) as f:
            labels[s["id"]]=f["y"]
    recomputed={}
    for row in seal["predictions"]:
        assert digest(row["path"])==row["sha256"]
        with np.load(row["path"],allow_pickle=False) as f:
            y,pred,logits=f["y"],f["pred"],f["logits"]
        assert np.array_equal(y,labels[row["scenario"]]) and np.array_equal(pred,logits.argmax(1))
        assert logits.shape==(2000,10) and np.isfinite(logits).all()
        values,matrix,_=scores(y,pred)
        key=(row["method"],row["seed"],row["scenario"])
        assert all(abs(values[k]-float(index[key][k]))<1e-9 for k in values)
        assert all(matrix[a,b]==confusion[(*key,a,b)] for a in range(10) for b in range(10))
        recomputed[key]=values
    grouped={}
    for method in plan["active_methods"]:
        for seed in (5101,5102,5103):
            for group,scenes in plan["metric_groups"].items():
                grouped[method,seed,group]={m:float(np.mean([recomputed[method,seed,s][m] for s in scenes])) for m in ("accuracy_pct","macro_f1_pct")}
            worst=min(SCENARIOS,key=lambda s:recomputed[method,seed,s["id"]]["accuracy_pct"])["id"]
            grouped[method,seed,"worst"]=recomputed[method,seed,worst]
    for row in read_csv(HERE/"results/S53_GROUP_METRICS.csv"):
        assert all(abs(float(row[k])-grouped[row["method"],int(row["seed"]),row["group"]][k])<1e-9 for k in ("accuracy_pct","macro_f1_pct"))
    for row in read_csv(HERE/"results/S53_SUMMARY.csv"):
        for metric in ("accuracy_pct","macro_f1_pct"):
            values=[grouped[row["method"],seed,row["group"]][metric] for seed in (5101,5102,5103)]
            assert abs(np.mean(values)-float(row[metric+"_mean"]))<1e-9
            assert abs(np.std(values,ddof=1)-float(row[metric+"_sd"]))<1e-9
    fits=[json.loads((RUNS/j["id"]/"result.json").read_text(encoding="utf-8")) for j in plan["jobs"]]
    record=dict(status="VERIFIED",models=24,prediction_files=240,prediction_instances=480000,
        optimizer_updates=sum(r["updates"] for r in fits),epochs=sum(r["epochs_completed"] for r in fits),
        logits_argmax_verified=True,target_labels_match_frozen_cache=True,all_confusion_cells_verified=True,
        scene_metrics_verified=True,group_metrics_verified=True,summary_and_sample_sd_verified=True,
        scientific_retraining=False,provenance=active_provenance())
    write_json(OUT/"S53_VERIFICATION.json",record)
    print("Verified all 24 seals, 240 predictions and 480000 decisions",flush=True)


@torch.inference_mode()
def convergence(plan):
    source=arrays(("train","validation"))
    records=[]
    for job in plan["jobs"]:
        setup(job["seed"])
        # Fit initialization explicitly disables cuDNN TF32 after inherited setup.
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        model=build(job["arm"],job["seed"]).cuda().eval()
        model.load_state_dict(torch.load(RUNS/job["id"]/"model.pt",map_location="cpu",weights_only=True))
        fit_record=json.loads((RUNS/job["id"]/"result.json").read_text(encoding="utf-8"))
        history=read_csv(RUNS/job["id"]/"history.csv")
        selected=history[fit_record["selected_epoch"]-1]
        row=dict(method=job["arm"],seed=job["seed"],epochs_completed=fit_record["epochs_completed"],
                 selected_epoch=fit_record["selected_epoch"],selected_validation_ce=fit_record["validation_ce"],
                 logged_selected_validation_accuracy_pct=100*float(selected["source_validation_accuracy"]))
        for role,(x,y) in source.items():
            logits=predict(model,job["arm"],x)
            pred=logits.argmax(1)
            histogram=torch.bincount(pred,minlength=10).cpu().tolist()
            row[role+"_clean_accuracy_pct"]=100*float((pred==y).float().mean())
            row[role+"_predicted_classes"]=sum(c>0 for c in histogram)
            row[role+"_dominant_prediction_pct"]=100*max(histogram)/len(y)
            row[role+"_prediction_histogram"]=json.dumps(histogram)
        vx,vy=source["validation"]
        if job["arm"]=="Shen-CIS-CE":
            from xa.frontends import awgn
            vx=awgn(vx,0,49,generator(530000+job["seed"]))
        selection_ce=float(F.cross_entropy(predict(model,job["arm"],vx),vy))
        row["replayed_selection_ce"]=selection_ce
        row["selection_ce_difference"]=selection_ce-fit_record["validation_ce"]
        assert abs(row["selection_ce_difference"])<2e-5,(job["id"],row["selection_ce_difference"])
        records.append(row)
        del model,logits,pred
        torch.cuda.empty_cache()
        print("Convergence audit",job["id"],round(row["validation_clean_accuracy_pct"],2),flush=True)
    write_csv(OUT/"S53_SOURCE_CONVERGENCE.csv",records)


@torch.inference_mode()
def diagnostics(plan):
    targets=target_arrays(("D1","D4","D9","D10"))
    source=arrays(("train","validation"))
    estimates=[]
    period=1e6/1024
    for role,(x,y) in {**source,**targets}.items():
        position=0
        for batch in x.split(256):
            z=torch.complex(batch[:,0],batch[:,1])
            left,right=z[:,:-1024],z[:,1024:]
            corr=(left.conj()*right).sum(1)
            coherence=corr.abs()/(left.abs().square().sum(1)*right.abs().square().sum(1)).sqrt().clamp_min(1e-20)
            cfo=torch.angle(corr)*period/(2*np.pi)
            for a,b in zip(cfo.cpu().tolist(),coherence.cpu().tolist(),strict=True):
                estimates.append(dict(role=role,packet_index=position,physical_tx=int(y[position])+31,
                    principal_cfo_hz=a,repeat_coherence=b,cfo_period_hz=period))
                position+=1
    write_csv(OUT/"S53_PRINCIPAL_CFO.csv",estimates)
    selected={}
    for role,(x,y) in targets.items():
        ids=torch.cat([torch.where(y==k)[0][:10] for k in range(10)])
        assert len(ids)==100
        selected[role]=(x[ids],y[ids])
    rows=[]
    for job in plan["jobs"]:
        setup(job["seed"])
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        model=build(job["arm"],job["seed"]).cuda().eval()
        model.load_state_dict(torch.load(RUNS/job["id"]/"model.pt",map_location="cpu",weights_only=True))
        for scene,(x,y) in selected.items():
            clean=predict(model,job["arm"],x).argmax(1)
            correct=clean==y
            for hz in plan["diagnostics"]["cfo_hz"]:
                pred=clean if hz==0 else predict(model,job["arm"],rotate(x,hz,0.)).argmax(1)
                n=int(correct.sum())
                rows.append(dict(method=job["arm"],seed=job["seed"],scenario=scene,additional_cfo_hz=hz,n=len(y),
                    accuracy_pct=100*float((pred==y).float().mean()),
                    decision_flip_pct=100*float((pred!=clean).float().mean()),clean_correct_n=n,
                    clean_correct_error_flip_pct=100*int((correct&(pred!=y)).sum())/n if n else None))
        del model
        torch.cuda.empty_cache()
    write_csv(OUT/"S53_CFO_SWEEP.csv",rows)
    write_json(OUT/"S53_DIAGNOSTIC_PROTOCOL.json",dict(provenance=active_provenance(),
        scenarios=["D1","D4","D9","D10"],packets_per_scene=100,selection="first ten frozen rows per TX",
        additional_cfo_hz=plan["diagnostics"]["cfo_hz"],
        cfo_estimator="Repeated-upchirp correlation, 1024 lag; principal value modulo 976.5625 Hz, not absolute CFO",
        retraining=False,target_driven_tuning=False))
    print("Frozen four-scene CFO diagnostic complete",flush=True)


@torch.inference_mode()
def costs(plan):
    records=[]
    macs=[]
    for method in plan["active_methods"]:
        setup(5101)
        model=build(method,5101).cuda().eval()
        model.load_state_dict(torch.load(RUNS/f"{method}__5101"/"model.pt",weights_only=True,map_location="cpu"))
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        for batch in (1,128):
            x=torch.randn((batch,2,8192),generator=torch.Generator().manual_seed(5000)).cuda()
            for _ in range(12):
                forward(model,method,x)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            elapsed=[]
            for _ in range(60):
                start=perf_counter_ns()
                forward(model,method,x)
                torch.cuda.synchronize()
                elapsed.append((perf_counter_ns()-start)/1e6)
            records.append(dict(method=method,seed=5101,batch=batch,parameters=sum(p.numel() for p in model.parameters()),
                hardware=torch.cuda.get_device_name(),precision="FP32; TF32 off",warmup=12,repetitions=60,
                boundary="GPU-resident raw IQ to logits; includes native preprocessing, excludes H2D",
                p50_ms=float(np.median(elapsed)),p95_ms=float(np.percentile(elapsed,95)),
                packets_per_second=1000*batch/float(np.mean(elapsed)),
                torch_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))
            del x
        if method in TOKENIZERS:
            tokenizer=copy.deepcopy(model.net.embedder.cnn_stem.tokenize).cpu()
            layers=convolution_accounting(tokenizer)
            macs.append(dict(method=method,tokenizer_conv_macs=sum(row["macs"] for row in layers),layers=layers))
        del model
        torch.cuda.empty_cache()
        print("Measured B1/B128",method,flush=True)
    write_csv(OUT/"S53_INFERENCE.csv",records)
    write_json(OUT/"S53_TOKENIZER_MACS.json",macs)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    plan=active_seal()
    verify_predictions(plan)
    convergence(plan)
    diagnostics(plan)
    costs(plan)
    write_json(OUT/"S53_POSTCHECK_SEAL.json",dict(status="COMPLETE",provenance=active_provenance(),
        files_sha256={p.name:digest(p) for p in OUT.iterdir() if p.suffix in (".csv",".json") and p.name!="S53_POSTCHECK_SEAL.json"},
        code_sha256=digest(Path(__file__)),scientific_retraining=False))
    write_json(OUT/"S53_NUMERICAL_MODES.json",dict(
        training="FP32 tensors, CUDA matmul TF32 disabled, cuDNN TF32 explicitly disabled in initialized()",
        frozen_target_evaluation="FP32 tensors, CUDA matmul TF32 disabled, inherited setup permits cuDNN TF32",
        postcheck_selection_replay="FP32 tensors, both TF32 flags disabled to match fit validation",
        postcheck_diagnostics_and_costs="FP32 tensors, both TF32 flags disabled",
        original_frozen_predictions_preserved=True))
