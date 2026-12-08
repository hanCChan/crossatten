"""Paper Fig5 LoRa configuration: geometry and finite-gradient preflight only."""
from audit_common import *
import numpy as np
import torch
from torch.nn import functional as F
from train import setup
from wifi_models import load,ASK


def build():
    module=load(ASK/'Lora/backbones/ResCISNet.py','_s65_native_ask_lora')
    # The paper uses eight candidates; do not silently inherit the different
    # six-candidate default from the released constructor.
    with torch.device('cuda'):
        return module.ResCISNet(num_classes=10,seq_len=8192,candidates=list(range(256,2049,256)))


def main():
    setup(65073)
    try:
        model=build().train()
        values=torch.randn(2,2,8192,device='cuda')
        output=model(values,tau=1.)
        loss=F.cross_entropy(output,torch.tensor([0,1],device='cuda'))
        loss.backward()
        assert output.shape==(2,10)
        assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
        assert model.ask.cutoff.selection_logits.grad.abs().sum()>0
        assert model.ask.koopman.theta.grad.abs().sum()>0
        record=dict(status='PASS_PAPER_LORA_CONFIGURATION_PREFLIGHT',time=now(),paper_path='D:/crossatten/ASKNet.pdf',paper_sha256=digest('D:/crossatten/ASKNet.pdf'),published_candidates=model.ask.cutoff.candidates,max_frequency_modes=model.ask.max_modes,output_shape=list(output.shape),parameters=sum(p.numel() for p in model.parameters()),complex_parameter_elements=sum(p.numel() for p in model.parameters() if p.is_complex()),all_gradients_finite=True,LSG_and_SKO_gradients_nonzero=True,paper_table_tau=1.,released_LoRa_tau_difference='TableI states tau1; released LoRa training entry defaults to linear5->0.1. Any formal fit must pre-register which recipe it follows, without target-based choice.',scientific_IQ_loaded=False,optimizer_updates=0,training_performed=False,inference_timing_performed=False,code_sha256={str(path):digest(path) for path in (Path(__file__),ASK/'Lora/backbones/ResCISNet.py',ASK/'Lora/run_CIS.py')})
    except Exception:
        import traceback
        record=dict(status='PREFLIGHT_FAILED',time=now(),traceback=traceback.format_exc(),scientific_IQ_loaded=False,optimizer_updates=0)
        write(EVIDENCE/'ASK_LORA_PAPER_PREFLIGHT.json',record)
        raise
    write(EVIDENCE/'ASK_LORA_PAPER_PREFLIGHT.json',record)
    print(json.dumps(record,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
