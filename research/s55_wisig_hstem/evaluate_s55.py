"""CR/CRD evaluation after all 72 models are sealed; no adaptation on targets."""
from train_s55 import *
from data_s55 import cell
from xa.wisig import RX,receivers

OUT=HERE/'results'

def metrics(y,pred,classes):
    matrix=np.bincount(y*classes+pred,minlength=classes*classes).reshape(classes,classes)
    support=matrix.sum(1);den=support+matrix.sum(0);tp=np.diag(matrix)
    f1=np.divide(2*tp,den,out=np.zeros(classes,dtype=float),where=den>0)
    return dict(accuracy_pct=100*float(tp.sum()/matrix.sum()),macro_f1_pct=100*float(f1.mean())),matrix

def evaluate():
    plan=verified_seal();OUT.mkdir(exist_ok=True)
    prediction_dir=EXEC/'predictions';prediction_dir.mkdir(exist_ok=True)
    per_rx=[];per_tx=[];runs=[];predictions=[]
    for job in plan['jobs']:
        setup(job['seed']);model=build(job['dataset'],job['method'],job['seed']).cuda().eval()
        model.load_state_dict(torch.load(RUNS/job['id']/'model.pt',map_location='cpu',weights_only=True))
        _,held=receivers(job['dataset'],job['fold']);classes=10 if job['dataset']=='ManyRx' else 6
        for task,days in (('CR',(1,2)),('CRD',(3,4))):
            all_y=[];all_pred=[];all_logits=[];all_rx=[];all_ids=[];all_day=[];receiver_metrics=[]
            for rx in held:
                blocks=[cell(job['dataset'],rx,day,'target',job['fold'],seal_checked=True) for day in days]
                packet={k:np.concatenate([r[k] for r in blocks]) for k in ('x','y','rx','ids','day')}
                with torch.inference_mode():
                    logits=torch.cat([model(features(torch.from_numpy(x).cuda())).cpu() for x in np.array_split(packet['x'],math.ceil(len(packet['x'])/256))]).numpy()
                guesses=logits.argmax(1);values,matrix=metrics(packet['y'],guesses,classes)
                base=dict(dataset=job['dataset'],method=job['method'],fold=job['fold'],seed=job['seed'],task=task)
                per_rx.append(dict(**base,rx=rx,packets=len(guesses),**values));receiver_metrics.append(values)
                for tx in range(classes):
                    n=int(matrix[tx].sum());correct=int(matrix[tx,tx])
                    per_tx.append(dict(**base,rx=rx,label=tx,support=n,correct=correct,recall_pct=100*correct/n if n else None))
                all_y.append(packet['y']);all_pred.append(guesses);all_logits.append(logits)
                all_rx.append(packet['rx']);all_ids.append(packet['ids']);all_day.append(packet['day'])
            y=np.concatenate(all_y);pred=np.concatenate(all_pred);overall,_=metrics(y,pred,classes)
            runs.append(dict(**base,packets=len(y),rx_equal_accuracy_pct=float(np.mean([r['accuracy_pct'] for r in receiver_metrics])),
                rx_equal_macro_f1_pct=float(np.mean([r['macro_f1_pct'] for r in receiver_metrics])),
                packet_accuracy_pct=overall['accuracy_pct'],packet_macro_f1_pct=overall['macro_f1_pct'],
                worst_rx_accuracy_pct=float(min(r['accuracy_pct'] for r in receiver_metrics))))
            path=prediction_dir/(job['id']+'__'+task+'.npz')
            np.savez_compressed(path,y=y,pred=pred,logits=np.concatenate(all_logits),rx=np.concatenate(all_rx),
                ids=np.concatenate(all_ids),day=np.concatenate(all_day))
            predictions.append(dict(job_id=job['id'],task=task,path=str(path),sha256=digest(path),packets=len(y)))
            print('S55 target',job['id'],task,round(runs[-1]['rx_equal_accuracy_pct'],4),flush=True)
        del model;torch.cuda.empty_cache()
    assert len(predictions)==144
    write_csv(OUT/'S55_RX_METRICS.csv',per_rx);write_csv(OUT/'S55_TX_RX_METRICS.csv',per_tx)
    write_csv(OUT/'S55_RUN_METRICS.csv',runs)
    summaries=[];paired=[];rng=np.random.default_rng(55501)
    for dataset in ('ManyRx','ManySig'):
        for task in ('CR','CRD'):
            means={}
            for method in METHODS:
                rows=[r for r in per_rx if (r['dataset'],r['task'],r['method'])==(dataset,task,method)]
                byseed=[np.mean([r['accuracy_pct'] for r in rows if r['seed']==seed]) for seed in SEEDS]
                byrx=[np.mean([r['accuracy_pct'] for r in rows if r['rx']==rx]) for rx in RX[dataset]]
                means[method]=np.array(byrx)
                raw=[r for r in runs if (r['dataset'],r['task'],r['method'])==(dataset,task,method)]
                packetacc=sum(r['packet_accuracy_pct']*r['packets'] for r in raw)/sum(r['packets'] for r in raw)
                boot=np.mean(means[method][rng.integers(0,len(byrx),size=(10000,len(byrx)))],1)
                summaries.append(dict(dataset=dataset,method=method,task=task,rx=len(byrx),seeds=3,
                    rx_equal_accuracy_pct=float(np.mean(byrx)),rx_equal_macro_f1_pct=float(np.mean([r['macro_f1_pct'] for r in rows])),
                    packet_accuracy_pct=float(packetacc),seed_sd_pp=float(np.std(byseed,ddof=1)),
                    worst_seed_averaged_rx_pct=float(min(byrx)),conditional_rx_ci_low_pct=float(np.quantile(boot,.025)),
                    conditional_rx_ci_high_pct=float(np.quantile(boot,.975))))
            for comparator in METHODS[1:]:
                delta=means[METHODS[0]]-means[comparator]
                boot=delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(1)
                paired.append(dict(dataset=dataset,task=task,reference=METHODS[0],comparator=comparator,
                    mean_gain_pp=float(delta.mean()),conditional_rx_ci_low_pp=float(np.quantile(boot,.025)),
                    conditional_rx_ci_high_pp=float(np.quantile(boot,.975)),worst_paired_rx_gain_pp=float(delta.min()),
                    positive_receivers=int((delta>0).sum()),receivers=len(delta)))
    write_csv(OUT/'S55_SUMMARY.csv',summaries);write_csv(OUT/'S55_PAIRED_RX.csv',paired)
    write(OUT/'S55_EVALUATION_SEAL.json',dict(status='COMPLETE',registration_sha256=digest(REG),training_seal_sha256=digest(SEAL),
        predictions=predictions,csv_sha256={p.name:digest(p) for p in OUT.glob('*.csv')},
        conditional_interval='Receiver-cluster resampling after averaging three fixed seeds; not a seed-population or independent-dataset CI'))

if __name__=='__main__':evaluate()
