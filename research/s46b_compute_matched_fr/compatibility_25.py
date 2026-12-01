"""25-class FR head and common-initialization check; synthetic only."""
from pathlib import Path
import hashlib,json,sys
import torch
from cm_lp_fr import ROOT,build_fr,shared_hash
sys.path.insert(0,str(ROOT/'research/s47_independent_lora'))
from compatibility_gate import build as old_build
HERE=Path(__file__).resolve().parent
def main():
    torch.set_num_threads(2);seed=5101;m=build_fr(seed,classes=25);h0=old_build('HStem-MHA',seed)
    assert shared_hash(m)==shared_hash(h0)
    x=torch.randn(2,2,8192,generator=torch.Generator().manual_seed(460302));y=m(x)
    assert list(y.shape)==[2,25] and torch.isfinite(y).all()
    torch.nn.functional.cross_entropy(y,torch.tensor([0,24])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    result=dict(status='PASS_SYNTHETIC_ONLY',candidate='CM-LP-FR',parameters=sum(p.numel() for p in m.parameters()),
        input_shape=list(x.shape),logits_shape=list(y.shape),finite_gradients=True,common_hstem_initial_sha256=shared_hash(h0),
        common_25_class_head_matches=True,formal_fits=0,scientific_model_inference=0,scientific_waveform_reads=0,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (HERE/'S47_FR_COMPATIBILITY_GATE.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\n')
    print('CM-LP-FR 25-class synthetic compatibility and HStem shared initialization pass; no formal fit.',flush=True)

if __name__=='__main__':main()
