"""Extend the pre-registration check using source data only; never evaluate a target."""
import external as e


def main():
    report=e.read(e.PUB/'S60A_ENGINEERING.json')
    matrix=e.jobs();channel=e.Channel('cuda');learning=[]
    for direction in e.DIRS:
        arrays=e.source(direction)
        x,y=arrays['train']['x'],arrays['train']['y']
        vx,vy=arrays['validation']['x'],arrays['validation']['y']
        for arm in e.ARMS[:2]:
            job=next(j for j in matrix if j['direction']==direction and j['arm']==arm and j['seed_label']==201)
            m,opt,sched,order,noise=e.initialize(job);history=[]
            initial=float(e.F.cross_entropy(e.predict(m,vx),vy))
            for ep in range(1,41):
                loss=e.epoch(m,opt,order,noise,channel,job,x,y)
                scores=e.predict(m,vx);ce=float(e.F.cross_entropy(scores,vy))
                history.append(dict(epoch=ep,training_objective=loss,source_CE=ce,
                    source_accuracy_pct=100*float((scores.argmax(1)==vy).float().mean()),
                    source_largest_predicted_class_fraction=float(e.torch.bincount(scores.argmax(1),minlength=10).max()/len(vy))))
                sched.step(ce)
                if ep==1 or ep%5==0:print(e.now(),'SOURCE40',direction,arm,ep,history[-1],flush=True)
                e.write_csv(e.PUB/f'S60A_SOURCE40_{direction}_{arm}.csv',history)
            selected=min(history,key=lambda r:r['source_CE'])
            learning.append(dict(direction=direction,arm=arm,initial_source_CE=initial,
                selected_source_epoch=selected['epoch'],minimum_source_CE=selected['source_CE'],
                selected_source_accuracy_pct=selected['source_accuracy_pct'],source_check_epochs=40,
                readiness_pass=selected['source_accuracy_pct']>30 and selected['source_largest_predicted_class_fraction']<.9))
            del m,opt,sched,order,noise,scores;e.torch.cuda.empty_cache()
        del arrays,x,y,vx,vy;e.torch.cuda.empty_cache()
    e.write(e.PUB/'S60A_SOURCE_READINESS.json',dict(status='PASS' if all(v['readiness_pass'] for v in learning) else 'SOURCE_REVIEW_REQUIRED',
        source_only=True,formal_stages=0,diagnostic_weights_discarded=True,checks=learning,
        updates=5040,previous_diagnostic_updates=report['source_diagnostic_updates'],
        policy='Run all four checks with the same native recipe; no target inspection or per-seed rescue.'))


if __name__=='__main__':main()
