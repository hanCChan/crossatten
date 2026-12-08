"""Read sealed source failures, measure feature/gradient collapse, never fit targets."""
from audit_common import *
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.signal import resample_poly
from data import prepare_source
from train import setup,build
from native_models import length_cis
from ma_repair import implementation


def main():
    setup(65070)
    rows=[]
    for path in sorted(RUNS.glob('*/result.json')):
        result=read(path)
        job=result['job']
        if job['method'] not in ('Shen-Length-Versatile-CNN','Ma-Siamese-NativeValidation'):
            continue
        for name,expected in result['sealed_sha256'].items():
            if digest(path.parent/name)!=expected:
                raise ValueError('Completed source fit changed')
        source,_=prepare_source(job)
        block=source['train']
        indices=np.concatenate([np.flatnonzero(block['y']==label)[:3] for label in range(10)])
        raw=block['x'][indices].copy()
        labels=torch.from_numpy(block['y'][indices]).long().cuda()
        del source,block
        if job['method'].startswith('Ma-'):
            module=implementation()
            model=module.SpecSiamese().cuda().eval()
            tensor=torch.from_numpy(raw).cuda()
            x=module.spectrum(torch.complex(tensor[:,0],tensor[:,1]))
        else:
            model=build(job).cuda().eval()
            tensor=torch.from_numpy(resample_poly(raw.astype(np.float64),1,4,axis=-1).astype(np.float32)).cuda()
            x=length_cis(tensor)
        model.load_state_dict(torch.load(path.parent/'model.pt',map_location='cpu',weights_only=True))
        activations={}
        handles=[]
        def hook(name):
            def measure(layer,inputs,output):
                value=output.detach()
                activations[name]=dict(shape=list(value.shape),zero_fraction=float((value==0).float().mean()),between_packet_RMS_std=float(value.flatten(1).std(0,unbiased=False).square().mean().sqrt()),RMS=float(value.square().mean().sqrt()))
            return measure
        for name,layer in model.named_modules():
            if name in ('blocks','dense','project','classifier','head'):
                handles.append(layer.register_forward_hook(hook(name)))
        output=model(x)
        logits=output[0] if isinstance(output,tuple) else output
        loss=F.cross_entropy(logits,labels)
        loss.backward()
        gradients={name:dict(L2=float(parameter.grad.norm()),nonzero_fraction=float((parameter.grad!=0).float().mean()),finite=bool(torch.isfinite(parameter.grad).all())) for name,parameter in model.named_parameters() if parameter.grad is not None}
        for handle in handles:
            handle.remove()
        rows.append(dict(job_id=job['id'],source_fit_result_sha256=digest(path),sealed_source_validation_accuracy_pct=result['validation']['accuracy_pct'],source_only_sample_size=len(raw),balanced_class_sample=True,input_packet_RMS_std=float(x.flatten(1).std(0,unbiased=False).square().mean().sqrt()),loss=float(loss.detach()),activations=activations,gradients=gradients,no_optimizer_constructed=True,no_weight_updates=True))
        print(job['id'],'val',result['validation']['accuracy_pct'],'features',activations.get('blocks'),flush=True)
        del model,x,tensor,logits,loss,labels,output
        torch.cuda.empty_cache()
    write(EVIDENCE/'LORA_SOURCE_COLLAPSE_DIAGNOSIS.json',dict(time=now(),status='SOURCE_ONLY_FEATURE_AND_GRADIENT_MEASUREMENTS',fits=rows,code_sha256=digest(__file__),target_IQ_loaded=False,target_statistics_used=False,causal_interpretation='Zero packet-dependent features and zero encoder CE gradients establish an absorbing classifier failure; this alone does not establish the initiating cause or an optimal repair learning rate.'))


if __name__=='__main__':
    main()
