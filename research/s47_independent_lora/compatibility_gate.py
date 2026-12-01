"""25-class CPU synthetic compatibility only. No data loader or fit entrypoint."""
from pathlib import Path
import hashlib,importlib.util,json,sys
import torch
from torch import nn
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'research/s46_compute_matched'))
from model import archived_build,stable_seed
sys.path.insert(0,str(ROOT/'24-lora-external-audit/phase2'))
sys.path.insert(0,str(ROOT/'24-lora-external-audit'))
spec=importlib.util.spec_from_file_location('_s47_sourcece',ROOT/'24-lora-external-audit/phase2/models.py')
external=importlib.util.module_from_spec(spec);spec.loader.exec_module(external)

def build(name,seed):
    if name=='Shen-CE':
        torch.manual_seed(seed);m=external.SourceCE()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(stable_seed('S47-Shen-CE-head',seed));m.classifier=nn.Linear(128,25)
            nn.init.xavier_uniform_(m.classifier.weight);nn.init.zeros_(m.classifier.bias)
    else:
        m=archived_build({'HStem-MHA':'H0','Long-Patch-MHA':'LP','Patch-Lite-MHA':'P0'}[name],seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(stable_seed('S47-common-head',seed));m.net.classifier=nn.Linear(64,25)
    return m

def main():
    torch.set_num_threads(2);rows=[]
    for name in ('HStem-MHA','Long-Patch-MHA','Patch-Lite-MHA','Shen-CE'):
        m=build(name,5101).cpu();m.train();g=torch.Generator().manual_seed(47001);x=torch.randn(2,2,8192,generator=g)
        y=m(x);assert y.shape==(2,25) and torch.isfinite(y).all()
        nn.functional.cross_entropy(y,torch.tensor([0,24])).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        row=dict(model=name,parameters=sum(p.numel() for p in m.parameters()),input_shape=list(x.shape),logits_shape=list(y.shape),finite_gradients=True)
        if name=='Shen-CE':
            from xa.frontends import shen_cis
            cis=shen_cis(x);assert list(cis.shape)==[2,1,52,126];row['cis_shape']=list(cis.shape)
            assert not hasattr(m,'rx_classifier');row['rx_classifier_removed']=True;row['encoder']='S24 full residual encoder, original flattened CIS head, not historical rank16'
        rows.append(row)
    result=dict(status='SYNTHETIC_COMPATIBILITY_PASS_NOT_TRAINING_AUTHORIZATION',models=rows,formal_fits=0,optimizer_steps=0,
                scientific_waveform_reads=0,scientific_model_inference=0,physical_protocol_frozen=False,author_confirmed=False,
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),device='cpu',torch=torch.__version__)
    (HERE/'S47_COMPATIBILITY_GATE.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('25-class synthetic forward/backward passed for all four models. Formal fits: 0.',flush=True)

if __name__=='__main__':main()
