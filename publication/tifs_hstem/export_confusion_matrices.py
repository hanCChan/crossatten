"""Recover matrices from frozen counts/predictions only. No IQ or model access."""
import csv,hashlib,io,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from build_tables import HERE,ROOT,read_inputs,git_bytes

def main():
    values,origins=read_inputs();revision=origins['geometry']['commit'];sources=[]
    def read(path):
        payload=git_bytes('show',revision+':'+path)
        sources.append(dict(commit=revision,path=path,sha256=hashlib.sha256(payload).hexdigest()))
        return list(csv.DictReader(io.StringIO(payload.decode('utf-8-sig'))))
    correct=read('25-tifs-integration/per_tx_rx.csv');errors=read('25-tifs-integration/confusion_pairs.csv')
    cells={};pair=defaultdict(lambda:np.zeros((10,10),dtype=np.int64))
    for r in correct:
        if r['view']!='native' or r['method'] not in ('h0','dann','ce'):continue
        key=(r['method'],r['rx']);t=int(r['tx_raw_id'])-31
        assert (key,t) not in cells;cells[key,t]=int(r['packets'])
        pair[key][t,t]=int(r['correct'])
    for r in errors:
        if r['view']!='native' or r['method'] not in ('h0','dann','ce'):continue
        t,p=int(r['true_tx_raw_id'])-31,int(r['predicted_tx_raw_id'])-31
        assert t!=p;pair[r['method'],r['rx']][t,p]+=int(r['count'])
    aggregate={}
    for m in ('ce','dann','h0'):
        rx={r:cm for (method,r),cm in pair.items() if method==m}
        assert len(rx)==10
        for r,cm in rx.items():
            for t in range(10):assert cm[t].sum()==cells[(m,r),t]==600
        aggregate[m]=sum(rx.values())
    # Verify every Ma packet identity against the already frozen S24 reference.
    predroot=Path('D:/crossatten/.execution-s42/ma/predictions')
    reference_root=ROOT.parent/'s24-lora-external-audit/24-lora-external-audit/phase2/budget_update/predictions'
    integrity=json.loads(git_bytes('show',origins['external']['commit']+':24-lora-external-audit/phase2/budget_update/PREDICTION_INTEGRITY.json'))
    expected={(r['job'],r['rx']):r['sha256'] for r in integrity['predictions']}
    ma=np.zeros((10,10),dtype=np.int64);ma_rx=defaultdict(lambda:np.zeros((10,10),dtype=np.int64));verified=[];joint=defaultdict(int)
    for filename,digest in values['ma']['predictions'].items():
        p=predroot/filename;payload=p.read_bytes();assert hashlib.sha256(payload).hexdigest()==digest
        fold,seed,rx=filename[:-4].split('_',2);f=int(fold[1:]);s=int(seed[1:]);job=f'h0__native__f{f}__s{s}'
        reference=reference_root/job/(rx+'.npz');ref_bytes=reference.read_bytes()
        assert hashlib.sha256(ref_bytes).hexdigest()==expected[job,rx]
        with np.load(io.BytesIO(payload),allow_pickle=False) as data,np.load(io.BytesIO(ref_bytes),allow_pickle=False) as ref:
            logits,y,rows=data['logits'],data['y'],data['rows']
            assert logits.shape==(2000,10) and y.shape==rows.shape==(2000,)
            assert np.isfinite(logits).all() and np.array_equal(y,ref['y']) and np.array_equal(rows,ref['rows'])
            assert np.array_equal(np.bincount(y,minlength=10),np.full(10,200))
            cm=np.bincount(10*y+logits.argmax(1),minlength=100).reshape(10,10)
            hcorrect=ref['logits'].argmax(1)==y;mcorrect=logits.argmax(1)==y
            for a,b,name in [(True,True,'both_correct'),(True,False,'hstem_correct_ma_wrong'),(False,True,'ma_correct_hstem_wrong'),(False,False,'both_wrong')]:
                joint[name]+=int(np.sum((hcorrect==a)&(mcorrect==b)))
        ma+=cm;ma_rx[rx]+=cm;verified.append(dict(file=filename,sha256=digest,reference_sha256=expected[job,rx],fold=f,seed=s,rx=rx,correct=int(cm.trace())))
    assert len(verified)==30;aggregate['ma']=ma
    for rx,cm in ma_rx.items():pair['ma',rx]=cm
    matrices={}
    for m in ('ce','dann','ma','h0'):
        cm=aggregate[m];assert cm.sum()==60000 and np.array_equal(cm.sum(1),np.full(10,6000))
        accuracy=float(cm.trace()/cm.sum());assert abs(accuracy-values['ma']['methods'][m]['acc'])<1e-12
        matrices[m]=dict(counts=cm.tolist(),row_normalized_pct=(cm/cm.sum(1,keepdims=True)*100).tolist(),
                        predictions=int(cm.sum()),correct=int(cm.trace()),errors=int(cm.sum()-cm.trace()),accuracy_pct=100*accuracy)
    rows=[];changes=[]
    for m,data in matrices.items():
        cm=np.asarray(data['counts'])
        for i in range(10):
            for j in range(10):rows.append(dict(method=m,true_tx=i+31,predicted_tx=j+31,count=int(cm[i,j]),row_normalized_pct=float(100*cm[i,j]/6000)))
    for other in ('ma','dann','ce'):
        delta=np.asarray(matrices[other]['counts'])-np.asarray(matrices['h0']['counts'])
        for i in range(10):
            for j in range(10):
                if i!=j:changes.append(dict(comparator=other,true_tx=i+31,predicted_tx=j+31,errors_reduced_by_hstem=int(delta[i,j])))
    out=HERE/'figure_data';out.mkdir(exist_ok=True)
    def csvfile(name,records):
        with (out/name).open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    csvfile('confusion_native_cells.csv',rows);csvfile('confusion_error_changes.csv',changes)
    per_rx=[dict(method=m,rx=rx,true_tx=i+31,predicted_tx=j+31,count=int(cm[i,j])) for (m,rx),cm in pair.items() for i in range(10) for j in range(10)]
    csvfile('confusion_native_per_rx.csv',per_rx)
    result=dict(protocol='Native P-H5x160',tx_ids=list(range(31,41)),aggregation='2 folds x 3 seeds x 10 held RX; 60000 prediction events, not independent acquisitions',
                matrices=matrices,sources=sources,ma_verified_predictions=verified,hstem_ma_joint_prediction_counts=dict(joint),new_model_inference=0,new_iq_reads=0,new_training=0)
    (out/'confusion_native.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print({m:(r['correct'],r['errors'],r['accuracy_pct']) for m,r in matrices.items()})

if __name__=='__main__':main()
