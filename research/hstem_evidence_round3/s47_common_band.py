"""Proposed common-band Shen-CE route, verified on synthetic signals only."""
import sys
from common import HERE, ROOT, sha, write
import torch
from torch import nn
from xa.frontends import band_limit, rms_normalize
from xa.models import ShenCISPipeline


class CommonBandShenCE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ShenCISPipeline(head='flatten', input_fmax=None, num_classes=25)

    def forward(self, x):
        return self.encoder(band_limit(rms_normalize(x),62500.,fs=1e6))


@torch.inference_mode()
def verify():
    torch.set_num_threads(2)
    torch.manual_seed(470302)
    t = torch.arange(8192,dtype=torch.float64)/1e6
    # Exact DFT bins avoid an out-of-band tone leaking into retained bins.
    a = torch.exp(2j*torch.pi*(256/8192*1e6)*t)
    b = torch.exp(2j*torch.pi*(1024/8192*1e6)*t)
    x = torch.view_as_real(a + .25*b).T.float().unsqueeze(0)
    filtered = band_limit(rms_normalize(x),62500.,fs=1e6)
    spectrum = torch.fft.fft(torch.complex(filtered[0,0],filtered[0,1])).abs()
    ratio = float(spectrum[1024]/spectrum[256])
    if ratio > 1e-6:
        raise ValueError('Out-of-band probe survived the shared passband')
    model = CommonBandShenCE().eval()
    direct, routed = model.encoder(filtered),model(x)
    if tuple(routed.shape) != (1,25) or not torch.equal(direct,routed):
        raise ValueError('Shared-prefix Shen-CE route mismatch')
    write(HERE/'S47_COMMON_BAND_GATE.json',dict(status='PASS_SYNTHETIC_INTERFACE_ONLY',
        sample_rate_hz=1e6,half_band_hz=62500,out_of_band_to_in_band_probe_ratio=ratio,
        logits_shape=list(routed.shape),explicit_prefix_parity=True,new_fits=0,scientific_iq_reads=0,
        code_sha256=sha(__file__),training_gate='OSU event isolation remains unresolved'))
    print('Common-band Shen-CE route checked on synthetic in-band / out-of-band tones.',flush=True)


if __name__=='__main__':
    verify()
