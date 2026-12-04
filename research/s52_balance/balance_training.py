"""S52 two-view CE/consistency trainer with full-epoch atomic recovery."""
import math
from balance_common import *
from train_final import initialize, state_dict, load_resume


def epoch_step(model,optimizer,order,channel,job,strategy,epoch,x,y):
    model.train()
    streams=[generator(stable_seed("S51-view",job["seed"],epoch,k)) for k in range(4)]
    sums=torch.zeros(4,device="cuda")
    batch=job["batch_unique_packets"]
    steps=job["updates_per_epoch"]
    for step,ids in enumerate(torch.randperm(len(y),device="cuda",generator=order).split(batch)):
        optimizer.param_groups[0]["lr"]=learning_rate((epoch-1)*steps+step,steps,job["epoch_limit"])
        augmented=views(x[ids],strategy,channel,streams)
        logits,z=logits_features(model,job["arm"],augmented)
        ce=F.cross_entropy(logits,y[ids].repeat(2))
        left,right=z.chunk(2)
        consistency=(1-F.cosine_similarity(left,right)).mean()
        loss=ce+pc_weight(strategy,epoch)*consistency
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),float("inf"),error_if_nonfinite=True)
        optimizer.step()
        sums+=torch.stack((ce.detach(),consistency.detach(),norm.detach(),loss.detach()))*len(ids)
    result=(sums/len(y)).tolist()
    if not all(math.isfinite(v) for v in result):
        raise ValueError("Nonfinite training statistics")
    return result


def fit(folder,job,strategy,arrays,provenance,balanced=False):
    if (folder/"result.json").exists():
        return verify_fit(folder,job,provenance)
    folder.mkdir(parents=True,exist_ok=True)
    model,optimizer,order,spare=initialize(job)
    cfg=dict(job=job,provenance=provenance,strategy=strategy,source_balanced_ce=balanced,
             torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    (x,y),(vx,vy)=[arrays[r] for r in SOURCE]
    channel=Channel("cuda")
    latest=folder/"resume.pt"
    history,best,best_epoch,best_ce=[],None,0,float("inf")
    if latest.exists():
        state=load_resume(latest,cfg,model,optimizer,order,spare)
        history,best,best_epoch,best_ce=[state[k] for k in ("history","best","best_epoch","best_ce")]
        del state
    else:
        write_json(folder/"config.json",cfg)
    for epoch in range(len(history)+1,job["epoch_limit"]+1):
        ce,pc,grad,total=epoch_step(model,optimizer,order,channel,job,strategy,epoch,x,y)
        if balanced:
            val_ce,accuracy,separation,_=previous_screen.validate(model,vx,vy)
        else:
            logits=predict(model,job["arm"],vx)
            val_ce=float(F.cross_entropy(logits,vy))
            accuracy=100*float((logits.argmax(1)==vy).float().mean())
            separation=None
        if not math.isfinite(val_ce):
            raise ValueError("Nonfinite validation CE")
        if val_ce<best_ce:
            best,best_epoch,best_ce=cpu_model(model),epoch,val_ce
        history.append(dict(epoch=epoch,classification_ce=ce,consistency=pc,gradient_norm=grad,
                            training_loss=total,pc_weight=pc_weight(strategy,epoch),
                            source_validation_ce=val_ce,source_validation_accuracy=accuracy/100,
                            source_centroid_distance=separation,learning_rate=optimizer.param_groups[0]["lr"]))
        atomic_torch(latest,state_dict(cfg,model,optimizer,order,spare,history=history,best=best,
                                      best_epoch=best_epoch,best_ce=best_ce))
        if epoch==1 or epoch%10==0:
            print(f"{job['id']} {strategy} {epoch}/{job['epoch_limit']} source {accuracy:.2f}%, best {best_epoch}",flush=True)
    atomic_torch(folder/"model.pt",best)
    write_csv(folder/"history.csv",history)
    result=dict(status="COMPLETE",job=job,provenance=provenance,selected_epoch=best_epoch,
                validation_ce=best_ce,epochs_completed=len(history),updates=len(history)*job["updates_per_epoch"],
                training_views=2*len(y)*len(history),
                sealed_sha256={name:sha(folder/name) for name in ("model.pt","config.json","history.csv")})
    write_json(folder/"result.json",result)
    print("SEALED",job["id"],strategy,"epoch",best_epoch,flush=True)
    return verify_fit(folder,job,provenance)


def entry_check():
    from pathlib import Path
    channel=Channel("cuda")
    x=torch.randn((4,2,8192),device="cuda",generator=generator(5200))
    y=torch.arange(4,device="cuda")
    spec=verify_registration()
    jobs=[next(j for j in spec["final"]["jobs"] if j["arm"]==a) for a in ARMS[:3]]
    replay={}
    for strategy in ("A3","A4"):
        outputs=[]
        for job in jobs:
            model,optimizer,order,spare=initialize(job)
            streams=[generator(900+k) for k in range(4)]
            states=[g.get_state() for g in streams]
            augmented=views(x,strategy,channel,streams)
            for g,state in zip(streams,states,strict=True):
                g.set_state(state)
            if not torch.equal(augmented,views(x,strategy,channel,streams)):
                raise ValueError("Augmentation replay failed")
            outputs.append(augmented)
            logits,z=logits_features(model,job["arm"],augmented)
            a,b=z.chunk(2)
            loss=F.cross_entropy(logits,y.repeat(2))+pc_weight(strategy,20)*(1-F.cosine_similarity(a,b)).mean()
            loss.backward()
            if not all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()):
                raise ValueError("Invalid gradients")
        if not all(torch.equal(outputs[0],v) for v in outputs[1:]):
            raise ValueError("Cross-model view mismatch")
        job={**jobs[0],"updates_per_epoch":2,"batch_unique_packets":2}
        model,optimizer,order,spare=initialize(job)
        epoch_step(model,optimizer,order,channel,job,strategy,1,x,y)
        checkpoint=OUT/f"{strategy}_smoke.pt"
        cfg=dict(strategy=strategy)
        atomic_torch(checkpoint,state_dict(cfg,model,optimizer,order,spare))
        uninterrupted=epoch_step(model,optimizer,order,channel,job,strategy,2,x,y)
        expected=cpu_model(model)
        model,optimizer,order,spare=initialize(job)
        load_resume(checkpoint,cfg,model,optimizer,order,spare)
        resumed=epoch_step(model,optimizer,order,channel,job,strategy,2,x,y)
        if uninterrupted!=resumed or any(not torch.equal(v,expected[k]) for k,v in cpu_model(model).items()):
            raise ValueError("Epoch recovery differs")
        replay[strategy]=dict(three_model_gradient_check=True,paired_augmentation=True,replay=True,epoch_resume_bit_exact=True)
    write_json(PUB/"S52_ENTRY_CHECK.json",replay)
