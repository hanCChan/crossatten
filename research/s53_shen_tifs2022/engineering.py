"""Synthetic checks for all S53 model entries without opening scientific IQ."""
from pathlib import Path
import time
import json
from execution import *
from dataset import EXEC,PUB,digest,write_json


def check():
    PUB.mkdir(parents=True,exist_ok=True)
    EXEC.mkdir(parents=True,exist_ok=True)
    records=[]
    for method in METHODS:
        rule=recipe(method)
        seed=5101
        setup(seed)
        torch.backends.cudnn.allow_tf32=False
        model=build(method,seed).cuda()
        job=dict(id=f"technical_{method}",arm=method,seed=seed,seed_label=seed,
                 batch_unique_packets=rule["batch"],epoch_limit=rule["epochs"],updates_per_epoch=1,
                 parameters=sum(p.numel() for p in model.parameters()),recipe=rule,
                 shared_initial_sha256=shared_hash(model) if method in TOKENIZERS else None)
        # Rebuild through the actual initialization entry.
        del model
        torch.cuda.empty_cache()
        model,opt,order,noise=initialized(job)
        x=torch.randn((rule["batch"],2,8192),device="cuda",generator=generator(5353))
        y=torch.arange(len(x),device="cuda")%10
        channel=Channel("cuda")
        torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        value=step_epoch(model,opt,order,noise,channel,job,1,x,y)
        if not all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()):
            raise ValueError("Missing or nonfinite gradient: "+method)
        scores=predict(model,method,x[:1])
        if scores.shape!=(1,10) or not scores.isfinite().all():
            raise ValueError("Incorrect inference shape: "+method)
        row=dict(method=method,parameters=job["parameters"],
                 real_degrees_of_freedom=sum(p.numel()*(2 if p.is_complex() else 1) for p in model.parameters()),
                 synthetic_original_batch=rule["batch"],finite_loss=True,finite_gradients=True,optimizer_step=True,
                 peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                 technical_seconds=time.perf_counter()-started,scientific_fit_initializations=0)
        if method in ("HStem-MHA",MA,"Shen-CIS-CE","IB-RFF-stage2","WaveMLP-adapted"):
            # State round trip through the same serialization and RNG helpers as formal fits.
            state=EXEC/(method+"_technical_resume.pt")
            atomic_torch(state,dict(model=cpu_model(model),optimizer=opt.state_dict(),rng=rng_state(order,noise)))
            expected_loss=step_epoch(model,opt,order,noise,channel,job,2,x,y)
            expected=cpu_model(model)
            saved=torch.load(state,map_location="cpu",weights_only=True)
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["optimizer"])
            restore_rng(saved["rng"],order,noise)
            actual_loss=step_epoch(model,opt,order,noise,channel,job,2,x,y)
            if expected_loss!=actual_loss or any(not torch.equal(v,expected[k]) for k,v in cpu_model(model).items()):
                raise ValueError("Epoch recovery differs: "+method)
            row["resume_bit_exact"]=True
            del saved,expected
        else:
            row["resume_bit_exact"]=None
        records.append(row)
        write_json(PUB/"S53_ENGINEERING_PROGRESS.json",dict(completed=records))
        print("S53 synthetic entry",method,"parameters",row["parameters"],"peak MiB",round(row["peak_allocated_mib"],1),flush=True)
        del model,opt,x,y,scores
        torch.cuda.empty_cache()
    write_json(PUB/"S53_ENGINEERING.json",dict(status="PASS_SYNTHETIC",models=records,formal_fits=0,
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
        source_code_sha256=digest(Path(__file__)),dependency_sha256=source_bindings(),
        input_scope="generated Gaussian IQ only"))
    print("All S53 synthetic model checks complete; no scientific fits",flush=True)


if __name__=="__main__":
    check()
