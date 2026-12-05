"""Bounded, declared source-only optimizer check before any formal S60-A fit."""
import external as e
from statistics import mean


def main():
    assert not e.REG.exists(),'Do not retune a frozen formal experiment'
    policy=dict(status='SOURCE_GRID_FROZEN',registered_at=e.now(),seeds=[201],epochs=40,
        grid={'Ma-SingleRX':[.0003,.0001,.00003],'FAN':[.001,.0003,.0001]},
        scheduler_warmup_epochs=30,selection='minimum mean best clean source CE across the two directions, tie lower learning rate',
        no_target_access=True,weights_discarded=True,changes='source-only scheduler delay; no architecture/objective/augmentation change')
    policy_path=e.PUB/'S60A_SOURCE_GRID.json'
    if policy_path.exists():
        prior=e.read(policy_path)
        assert all(prior[k]==v for k,v in policy.items() if k!='registered_at')
    else:e.write(policy_path,policy)
    matrix=e.jobs();channel=e.Channel('cuda');records=[]
    for arm,rates in policy['grid'].items():
        for lr in rates:
            for direction in e.DIRS:
                key=f'{direction}_{arm}_lr{lr:g}';path=e.PUB/f'S60A_SOURCE_GRID_{key}.json'
                if path.exists():records.append(e.read(path));continue
                arrays=e.source(direction);x,y=arrays['train']['x'],arrays['train']['y'];vx,vy=arrays['validation']['x'],arrays['validation']['y']
                job=dict(next(j for j in matrix if j['direction']==direction and j['arm']==arm and j['seed_label']==201),lr=lr)
                m,opt,sched,order,noise=e.initialize(job);history=[]
                for ep in range(1,41):
                    loss=e.epoch(m,opt,order,noise,channel,job,x,y);scores=e.predict(m,vx);ce=float(e.F.cross_entropy(scores,vy))
                    history.append(dict(epoch=ep,training_objective=loss,source_CE=ce,
                        source_accuracy_pct=100*float((scores.argmax(1)==vy).float().mean()),
                        source_largest_class_fraction=float(e.torch.bincount(scores.argmax(1),minlength=10).max()/len(vy))))
                    if ep>30:sched.step(ce)
                    e.write_csv(e.PUB/f'S60A_SOURCE_GRID_{key}.csv',history)
                    if ep==1 or ep%10==0:print(e.now(),'SOURCE GRID',key,ep,history[-1],flush=True)
                best=min(history,key=lambda r:r['source_CE'])
                record=dict(arm=arm,lr=lr,direction=direction,seed_label=201,best=best,
                    updates=40*job['updates_per_epoch'],policy_sha256=e.digest(policy_path))
                e.write(path,record);records.append(record)
                del m,opt,sched,order,noise,arrays,x,y,vx,vy,scores;e.torch.cuda.empty_cache()
    selected={}
    for arm,rates in policy['grid'].items():
        ranked=[(mean(r['best']['source_CE'] for r in records if r['arm']==arm and r['lr']==lr),lr) for lr in rates]
        value,lr=min(ranked);chosen=[r for r in records if r['arm']==arm and r['lr']==lr]
        selected[arm]=dict(lr=lr,mean_source_CE=value,scheduler_warmup_epochs=30,
            minimum_epochs_before_early_stop=40,checks=chosen,
            readiness_pass=all(r['best']['source_accuracy_pct']>30 and r['best']['source_largest_class_fraction']<.9 for r in chosen))
    e.write(e.PUB/'S60A_SOURCE_DECISION.json',dict(status='PASS' if all(r['readiness_pass'] for r in selected.values()) else 'SOURCE_REVIEW_REQUIRED',
        selected=selected,policy_sha256=e.digest(policy_path),target_access=False,
        source_grid_updates=sum(r['updates'] for r in records),previous_source_check_updates=6300,weights_discarded=True))


if __name__=='__main__':main()
