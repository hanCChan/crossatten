"""Source-only paired two-view screening, with epoch-atomic recovery."""
import math
from statistics import mean
from physical import (ARMS, Channel, STRESS, augmented_views, centroids, generator, intervene,
                      logits_features, torch, F)
from cohort import OUT, PUB, SOURCE, context, iq_arrays, ledgers, prepare, read_csv
from run_experiment import (atomic_torch, build, cpu_model, exclusive, learning_rate, read_json,
                            rng_state, restore_rng, setup, sha, stable_seed, write_csv, write_json)


@torch.inference_mode()
def validate(model,x,y):
    model.eval()
    logits,z = zip(*(logits_features(model,ARMS[0],b) for b in x.split(96)))
    logits,z = torch.cat(logits),torch.cat(z)
    losses = F.cross_entropy(logits,y,reduction="none")
    correct = (logits.argmax(1)==y).float()
    ce = torch.stack([losses[y==k].mean() for k in range(10)]).mean()
    acc = torch.stack([correct[y==k].mean() for k in range(10)]).mean()
    sep = torch.pdist(centroids(F.normalize(z),y)).mean()
    return float(ce),100*float(acc),float(sep),correct


def fit(folder,arm,fold,x,y,vx,vy,bound,protocol_sha):
    folder.mkdir(parents=True,exist_ok=True)
    seed = stable_seed("S51-B-paired",5101,fold)
    cfg = dict(strategy=arm,fold=fold,seed=seed,protocol_sha256=protocol_sha,epochs=80,
               batch=64,train_packets=len(x),validation_packets=len(vx),cfo_bound=bound)
    if (folder/"seal.json").exists():
        seal = read_json(folder/"seal.json")
        if seal["config"]!=cfg or any(sha(folder/k)!=v for k,v in seal["hashes"].items()):
            raise ValueError("Sealed screening artifacts changed")
        return seal
    setup(seed)
    torch.backends.cudnn.allow_tf32=False
    model=build(ARMS[0],seed).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0005)
    order=generator(seed)
    spare=generator(seed+1)
    channel=Channel("cuda")
    steps=math.ceil(len(y)/64)
    resume=folder/"resume.pt"
    history=[]
    best_loss,best_epoch,best=float("inf"),0,None
    if resume.exists():
        state=torch.load(resume,weights_only=True,map_location="cpu")
        if state["config"]!=cfg:
            raise ValueError("Resume protocol mismatch")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        restore_rng(state["rng"],order,spare)
        history,best_loss,best_epoch,best=(state[k] for k in ("history","best_loss","best_epoch","best"))
        del state
    for epoch in range(len(history)+1,81):
        model.train()
        sums=torch.zeros(4,device="cuda")
        streams=[generator(stable_seed("S51-view",seed,epoch,n)) for n in range(3)]
        weight=.1*min(1.,max(0.,(epoch-5)/10)) if arm=="A3" else 0.
        for step,ix in enumerate(torch.randperm(len(y),device="cuda",generator=order).split(64)):
            opt.param_groups[0]["lr"]=learning_rate((epoch-1)*steps+step,steps,80)
            raw=augmented_views(x[ix],arm,bound,channel,streams)
            logits,z=logits_features(model,ARMS[0],raw)
            ce=F.cross_entropy(logits,y[ix].repeat(2))
            a,b=z.chunk(2)
            pc=(1-F.cosine_similarity(a,b)).mean()
            loss=ce+weight*pc
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),float("inf"),error_if_nonfinite=True)
            opt.step()
            sums+=torch.stack((ce.detach(),pc.detach(),grad.detach(),loss.detach()))*len(ix)
        ce_val,acc,sep,_=validate(model,vx,vy)
        ce,pc,grad,loss=(sums/len(y)).tolist()
        if not all(map(math.isfinite,(ce_val,acc,sep,ce,pc,grad,loss))):
            raise ValueError("Nonfinite fit metric")
        if ce_val<best_loss:
            best_loss,best_epoch,best=ce_val,epoch,cpu_model(model)
        history.append(dict(epoch=epoch,training_loss=loss,classification_ce=ce,consistency=pc,
                            pc_weight=weight,gradient_norm=grad,source_clean_ce=ce_val,
                            source_clean_tx_accuracy_pct=acc,source_centroid_distance=sep))
        atomic_torch(resume,dict(config=cfg,model=cpu_model(model),optimizer=opt.state_dict(),rng=rng_state(order,spare),
                                 history=history,best=best,best_epoch=best_epoch,best_loss=best_loss))
        if epoch==1 or epoch%10==0:
            print(f"{arm} fold {fold} epoch {epoch}/80, source clean {acc:.2f}%",flush=True)
    atomic_torch(folder/"model.pt",best)
    write_csv(folder/"history.csv",history)
    seal=dict(config=cfg,best_epoch=best_epoch,best_ce=best_loss,updates=steps*80,forward_views=2*len(y)*80,
              parameters=sum(v.numel() for v in model.parameters()),hashes={n:sha(folder/n) for n in ("model.pt","history.csv")})
    write_json(folder/"seal.json",seal)
    return seal


@torch.inference_mode()
def score(folder,seal,vx,vy,edge,records):
    cfg=seal["config"]
    model=build(ARMS[0],cfg["seed"]).cuda().eval()
    model.load_state_dict(torch.load(folder/"model.pt",weights_only=True))
    channel=Channel("cuda")
    rows=[]
    for k,kind in enumerate(("clean",*STRESS)):
        rng=generator(stable_seed("S51-held-stress",cfg["fold"],k))
        changed=torch.cat([intervene(vx[i:i+64],kind,edge[i:i+64],channel,rng) for i in range(0,len(vx),64)])
        ce,acc,sep,correct=validate(model,changed,vy)
        per_record={}
        for name,flag in zip(records,correct.tolist(),strict=True):
            per_record.setdefault(name,[]).append(flag)
        for name,flags in sorted(per_record.items()):
            rows.append(dict(strategy=cfg["strategy"],fold=cfg["fold"],intervention=kind,record=name,
                             n=len(flags),correct=int(sum(flags)),record_accuracy_pct=100*mean(flags),
                             tx_balanced_accuracy_pct=acc,tx_balanced_ce=ce,centroid_separation=sep))
    write_csv(folder/"held_records.csv",rows)
    return rows


def run():
    spec=prepare()
    protocol_sha=sha(PUB/"S51_B_REGISTRATION.json")
    with exclusive(OUT/"screen"):
        x,y=iq_arrays(SOURCE)
        edges=context(SOURCE)
        table=read_csv(PUB/"S51_SOURCE_FOLDS.csv")
        summaries=[]
        for fold_spec in spec["folds"]:
            fold=fold_spec["fold"]
            split=[r for r in table if int(r["fold"])==fold]
            train=[int(r["source_index"]) for r in split if r["role"]=="train"]
            val=[r for r in split if r["role"]=="validation"]
            vi=[int(r["source_index"]) for r in val]
            tx,ty,vx,vy=x[train],y[train],x[vi],y[vi]
            for arm in spec["fit"]["strategies"]:
                folder=OUT/"screen"/f"{arm}_fold{fold}"
                seal=fit(folder,arm,fold,tx,ty,vx,vy,fold_spec["cfo"]["bound_hz"],protocol_sha)
                rows=score(folder,seal,vx,vy,edges[vi],[r["record"] for r in val])
                clean=[r for r in rows if r["intervention"]=="clean"]
                stress={r["intervention"]:r["tx_balanced_accuracy_pct"] for r in rows if r["intervention"]!="clean"}
                summaries.append(dict(strategy=arm,fold=fold,best_epoch=seal["best_epoch"],updates=seal["updates"],
                                      clean_pct=clean[0]["tx_balanced_accuracy_pct"],stress_pct=mean(stress.values()),
                                      worst_record_pct=min(r["record_accuracy_pct"] for r in clean)))
                print(f"sealed {arm} fold {fold}: {summaries[-1]}",flush=True)
        write_csv(PUB/"S51_B_FOLDS.csv",summaries)
        means={a:{k:mean(r[k] for r in summaries if r["strategy"]==a) for k in ("clean_pct","stress_pct","worst_record_pct")}
               for a in spec["fit"]["strategies"]}
        base=means["A0"]
        eligible=[a for a in ("A1","A2","A3") if means[a]["clean_pct"]>=base["clean_pct"]-1
                  and means[a]["stress_pct"]>=base["stress_pct"]+1 and means[a]["worst_record_pct"]>=base["worst_record_pct"]]
        best=max((means[a]["stress_pct"] for a in eligible),default=0)
        choice=next((a for a in eligible if means[a]["stress_pct"]>=best-1),"A0")
        write_json(PUB/"S51_B_DECISION.json",dict(protocol_sha256=protocol_sha,values=means,eligible=eligible,
                                                  selected=choice,full_source_bound_hz=spec["source_pool_cfo"]["bound_hz"]))
        print("Source-only decision:",choice,flush=True)


if __name__=="__main__":
    run()

