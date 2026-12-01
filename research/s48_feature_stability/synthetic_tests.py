"""Tests that make false stability/collapse and content loss observable."""
from pathlib import Path
import hashlib,json
import numpy as np
from metrics import diagnostics,accuracy_drop
from perturbations import cfo,phase,iq_imbalance,timing_pair,selective_fir_pair
HERE=Path(__file__).resolve().parent

def main():
    rng=np.random.default_rng(480201);labels=np.tile(np.repeat(np.arange(3),8),2);rx=np.repeat([0,1],24)
    centers=np.eye(3,6);x=centers[labels]+.1*rng.standard_normal((48,6))
    identity=diagnostics(x,x,labels,rx);assert identity['D']==0 and identity['R']==0 and identity['diagnostic_noncollapse_gate']
    constant=np.ones_like(x);collapse=diagnostics(constant,constant,labels,rx)
    assert collapse['D']==0 and collapse['R'] is None and not collapse['diagnostic_noncollapse_gate'] and collapse['effective_rank_clean']==0
    try:diagnostics(np.zeros_like(x),np.zeros_like(x),labels,rx)
    except ValueError:zero_rejected=True
    else:raise AssertionError('Zero features must not masquerade as stable')
    drift=diagnostics(x,x+.05*rng.standard_normal(x.shape),labels,rx)
    perm=rng.permutation(len(x));permuted=diagnostics(x[perm],x[perm],labels[perm],rx[perm]);assert abs(permuted['B_clean']-identity['B_clean'])<1e-12
    z=rng.standard_normal((2,64))+1j*rng.standard_normal((2,64))
    assert np.array_equal(cfo(z,0),z) and np.array_equal(phase(z,0),z) and np.array_equal(iq_imbalance(z,0),z)
    timing_checks=[]
    for offset in (-9,-4,-1,0,1,4,9):
        y,c=timing_pair(z,offset);k=abs(offset)
        assert abs(np.sum(abs(y)**2)-np.sum(abs(c)**2))<1e-10
        if offset>0:assert np.array_equal(y[...,k:],c[...,:-k])
        elif offset<0:assert np.array_equal(y[...,:-k],c[...,k:])
        timing_checks.append(dict(offset=offset,same_nonzero_content=True,same_energy=True))
    y,c=selective_fir_pair(z,0);assert np.array_equal(y,c)
    logits=np.eye(3)[labels];drop=accuracy_drop(logits,logits,labels,rx);assert drop['drop_pp']==0
    corrupted=accuracy_drop(logits,np.roll(logits,1,axis=1),labels,rx)
    assert corrupted['drop_pp']==100 and corrupted['macro_f1_drop_pp']==100
    record=dict(stage='S48',status='METRIC_AND_TRANSFORM_TESTS_PASS_DESIGN_ONLY',client_date='2026-12-01',
        identity_metrics=identity,constant_feature_collapse=collapse,zero_norm_rows_rejected=zero_rejected,
        nonzero_toy_perturbation_metrics=drift,timing_content_controls=timing_checks,identity_classification_drop=drop,
        class_permutation_classification_drop=corrupted,
        scientific_model_inference=0,scientific_waveform_reads=0,formal_fits=0,
        code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')})
    (HERE/'S48_SYNTHETIC_GATE.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print('S48 synthetic tests pass: identity, paired content, zero norms and collapsed features handled; no scientific models/data read.',flush=True)

if __name__=='__main__':main()
