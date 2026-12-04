"""Uniform A/B Dev evaluation after all six B checkpoints are sealed."""
from train_s56 import *
from data_s56 import cell,RX
import pandas as pd

def metrics(y,p):
    cm=np.bincount(y*10+p,minlength=100).reshape(10,10)
    tp=np.diag(cm);den=cm.sum(0)+cm.sum(1)
    return dict(accuracy_pct=100*float(tp.sum()/cm.sum()),
        macro_f1_pct=100*float(np.divide(2*tp,den,out=np.zeros(10),where=den>0).mean())),cm

def main():
    plan=verified_seal();freeze=read(FREEZE);OUT.mkdir(exist_ok=True);preds=EXEC/'predictions';preds.mkdir(exist_ok=True)
    if (OUT/'S56_EVALUATION_SEAL.json').exists():raise FileExistsError('Keep frozen A/B predictions')
    rows=[];predictions=[];per_tx=[]
    for job in plan['jobs']:
        raw=[]
        for rx in PROTOCOL['folds'][job['fold']]['dev_val']:
            d=cell(job['fold'],rx,'target',seal_checked=True)
            raw.append({k:np.asarray(d[k]) for k in ('x','y','ids','rows')}|dict(rx=np.full(2000,RX.index(rx),dtype=np.int64)))
        pool={k:np.concatenate([r[k] for r in raw]) for k in ('x','y','ids','rows','rx')}
        for arm in ('A_original','B_W0'):
            setup(job['data_seed']);model=build(job['data_seed'])
            if arm=='A_original':
                ref=next(r for r in freeze['references'] if (r['fold'],r['seed'])==(job['fold'],job['seed']))
                path=Path(ref['checkpoint']);assert digest(path)==ref['checkpoint_sha256']
            else:path=RUNS/job['id']/'model.pt'
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));model=model.cuda().eval()
            with torch.inference_mode():
                logits=torch.cat([model(torch.from_numpy(np.ascontiguousarray(b)).cuda()).cpu() for b in np.array_split(pool['x'],math.ceil(len(pool['y'])/128))]).numpy()
            assert np.isfinite(logits).all();pred=logits.argmax(1)
            for rx in PROTOCOL['folds'][job['fold']]['dev_val']:
                mask=pool['rx']==RX.index(rx);m,cm=metrics(pool['y'][mask],pred[mask])
                rows.append(dict(arm=arm,fold=job['fold'],seed=job['seed'],rx=rx,packets=int(mask.sum()),**m))
                for tx in range(10):
                    per_tx.append(dict(arm=arm,fold=job['fold'],seed=job['seed'],rx=rx,label=tx,
                        support=int(cm[tx].sum()),correct=int(cm[tx,tx]),recall_pct=100*float(cm[tx,tx]/cm[tx].sum())))
            destination=preds/f'{arm}_f{job["fold"]}_s{job["seed"]}.npz'
            np.savez_compressed(destination,y=pool['y'],pred=pred,logits=logits,ids=pool['ids'],rx=pool['rx'],raw_row=pool['rows'])
            predictions.append(dict(arm=arm,fold=job['fold'],seed=job['seed'],path=str(destination),sha256=digest(destination),
                checkpoint_sha256=digest(path),packets=len(pred)))
            print('S56 Dev',arm,job['fold'],job['seed'],round(100*float(np.mean(pred==pool['y'])),4),flush=True)
            del model;torch.cuda.empty_cache()
    write_csv(OUT/'S56_RX_METRICS.csv',rows);write_csv(OUT/'S56_TX_RX_METRICS.csv',per_tx)
    f=pd.DataFrame(rows);fits=f.groupby(['arm','fold','seed'],as_index=False)[['accuracy_pct','macro_f1_pct']].mean()
    fits.to_csv(OUT/'S56_FIT_METRICS.csv',index=False)
    summaries=[];rng=np.random.default_rng(56026)
    for arm,g in f.groupby('arm'):
        rx=g.groupby('rx').accuracy_pct.mean();seed=g.groupby('seed').accuracy_pct.mean()
        bootstrap=rx.to_numpy()[rng.integers(0,len(rx),(10000,len(rx)))].mean(1)
        summaries.append(dict(arm=arm,accuracy_pct=float(g.accuracy_pct.mean()),macro_f1_pct=float(g.macro_f1_pct.mean()),
            seed_sd_pp=float(seed.std(ddof=1)),worst_rx=rx.idxmin(),worst_rx_accuracy_pct=float(rx.min()),
            conditional_rx_ci_low_pct=float(np.quantile(bootstrap,.025)),conditional_rx_ci_high_pct=float(np.quantile(bootstrap,.975))))
    write_csv(OUT/'S56_SUMMARY.csv',summaries)
    paired=f.pivot(index=['fold','seed','rx'],columns='arm',values='accuracy_pct')
    delta=paired.B_W0-paired.A_original;byrx=delta.groupby('rx').mean();byfit=delta.groupby(['fold','seed']).mean();byfold=delta.groupby('fold').mean()
    bootstrap=byrx.to_numpy()[rng.integers(0,10,(10000,10))].mean(1)
    write(OUT/'S56_COMPARISON.json',dict(B_minus_A_pp=float(delta.mean()),conditional_rx_ci95_pp=np.quantile(bootstrap,[.025,.975]).tolist(),
        per_rx_gain_pp=byrx.to_dict(),per_fold_gain_pp={str(k):v for k,v in byfold.items()},
        per_fit_gain_pp={f'f{k[0]}_s{k[1]}':v for k,v in byfit.items()},positive_fits=int((byfit>0).sum()),positive_rx=int((byrx>0).sum()),
        primary_A='same historical A weights reevaluated with both TF32 flags off',historical_A_97_335_preserved=True,
        training_budget_matched=False,individual_EMA_or_BN_causal_contribution_identified=False))
    write(OUT/'S56_EVALUATION_SEAL.json',dict(status='COMPLETE',registration_sha256=digest(REG),training_seal_sha256=digest(SEAL),
        predictions=predictions,completed_at=now(),csv_sha256={p.name:digest(p) for p in OUT.glob('*.csv')},
        comparison_sha256=digest(OUT/'S56_COMPARISON.json')))

if __name__=='__main__':main()
