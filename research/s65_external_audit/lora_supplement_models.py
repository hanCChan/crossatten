"""Pinned external cores and disclosed source-only LoRa adapters."""
from audit_common import *
from wifi_models import load, ASK, wave_module
import ast
import types
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FED = EXEC/'upstream/federatedRFFI'


class ExactKoopman(nn.Module):
    """Same full QR operator, associated as matrix-vector products.

    x (U diag(exp(i theta)) U^H)^T = ((x conj(U)) exp(i theta)) U^T.
    No low-rank, diagonal, truncated or frozen approximation is introduced.
    """
    def __init__(self, original):
        super().__init__()
        self.U, self.theta = original.U, original.theta
        self._cached = None

    def forward(self, x):
        versions = (self.U._version, self.theta._version)
        if self.training or torch.is_grad_enabled():
            self._cached = None
            q = torch.linalg.qr(self.U)[0]
            phase = torch.exp(1j*self.theta)
        else:
            if self._cached is None or self._cached[0] != versions:
                self._cached = (versions, torch.linalg.qr(self.U)[0], torch.exp(1j*self.theta))
            _, q, phase = self._cached
        return ((x@q.conj())*phase)@q.T


def fed_cis(x):
    # Native loader takes every second sample:8192 ->4096; boxcar64/hop32.
    z = torch.complex(x[:,0,::2].double(), x[:,1,::2].double())
    z = z/z.abs().square().mean(-1, keepdim=True).sqrt()
    spectrum = torch.fft.fft(z.unfold(-1,64,32), dim=-1)/64
    spectrum = torch.fft.fftshift(spectrum, dim=-1).transpose(1,2)+1e-12
    value = torch.log10((spectrum[:,:,1:]/spectrum[:,:,:-1]).abs().square())
    return value[:,19:45].float().unsqueeze(1)


class FederatedCentral(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = load(FED/'models.py','_s65_fed_official_models').SimCLRNet('unified_source')
        self.head = nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Linear(64,10))

    def forward(self, x):
        return self.head(self.encoder(fed_cis(x)))


def fed_loss(left, right, temperature=.05):
    values = F.normalize(torch.cat((right,left)),dim=1)
    similarities = values@values.T/temperature
    similarities.fill_diagonal_(-torch.inf)
    n = len(left)
    target = (torch.arange(2*n,device=values.device)+n)%(2*n)
    return F.cross_entropy(similarities,target)


def fed_augment(x):
    """Same-packet independent multipath/AWGN views, restricted to source IQ.

    Exponential PDP RMS5..300ns and Doppler0..5Hz. Finite5-tap,8-tone Jakes
    interpolation is disclosed instead of claiming pyphysim simulator identity.
    The native50% multipath probability and uniform0..79dB AWGN are retained.
    """
    z = torch.complex(x[:,0],x[:,1])
    b, length = z.shape
    delay_spread = (5+295*torch.rand(b,1,device=x.device))*1e-9
    delays = torch.arange(5,device=x.device)[None,:]/1e6
    pdp = torch.exp(-delays/delay_spread)
    pdp = pdp/pdp.sum(1,keepdim=True)
    angles = 2*torch.pi*torch.rand(b,5,8,device=x.device)
    phase = 2*torch.pi*torch.rand(b,5,8,device=x.device)
    doppler = 5*torch.rand(b,1,1,device=x.device)
    start = torch.exp(1j*phase).sum(-1)/np.sqrt(8)
    end = torch.exp(1j*(phase+2*torch.pi*doppler*angles.cos()*length/1e6)).sum(-1)/np.sqrt(8)
    t = torch.linspace(0,1,length,device=x.device)
    fading = (start[:,:,None]*(1-t)+end[:,:,None]*t)*pdp.sqrt()[:,:,None]
    multipath = torch.zeros_like(z)
    for tap in range(5):
        if tap == 0:
            multipath += fading[:,tap]*z
        else:
            multipath[:,tap:] += fading[:,tap,tap:]*z[:,:-tap]
    use = torch.rand(b,1,device=x.device)<.5
    z = torch.where(use,multipath,z)
    snr = 79*torch.rand(b,1,device=x.device)
    scale = (z.abs().square().mean(1,keepdim=True)/(2*10**(snr/10))).sqrt()
    z = z+scale*torch.complex(torch.randn_like(z.real),torch.randn_like(z.real))
    return torch.stack((z.real,z.imag),1)


def build(job):
    if job['method']=='Shen-TIFS22-Triplet-CIS':
        from shen_tifs22_native import Extractor
        return Extractor(job['seed'])
    if job['method']=='ASKNet-LoRa-Paper':
        module = load(ASK/'Lora/backbones/ResCISNet.py','_s65_native_ask_lora_supplement')
        model = module.ResCISNet(num_classes=10,seq_len=8192,candidates=list(range(256,2049,256)))
        model.ask.koopman = ExactKoopman(model.ask.koopman)
        return model
    if job['method']=='WaveMLP-LoRa-Unified':
        return wave_module().MyModel(seq_len=8192,in_chans=2,patch_size=64,stride=32,embed_dim=128,
                                    num_classes=10,mlp_ratio=2.,dr=.5,use_wavelet=True,
                                    wavelet_levels=5,wavelet_kernel_size=32,wavelet_init='randn',wavelet_learnable=True)
    if job['method']=='Federated-Centralized-Contrastive':
        return FederatedCentral()
    raise ValueError('Unregistered LoRa supplemental method')


def logits(model, job, x):
    result = model(x)
    return result[0] if job['method'].startswith('WaveMLP') else result


def engineering():
    """CPU reference checks, no training/target IQ or GPU latency measurement."""
    from scipy.signal import stft
    torch.manual_seed(65074)
    raw = torch.randn(2,2,8192)
    actual = fed_cis(raw).numpy()
    reference = []
    for value in raw.numpy():
        z = value[0,::2].astype(np.float64)+1j*value[1,::2].astype(np.float64)
        z /= np.sqrt(np.mean(np.abs(z)**2))
        _,_,s = stft(z,window='boxcar',nperseg=64,noverlap=32,nfft=64,return_onesided=False,boundary=None,padded=False)
        s = np.fft.fftshift(s,axes=0)+1e-12
        reference.append(np.log10(np.abs(s[:,1:]/s[:,:-1])**2)[19:45])
    cis_error = float(np.max(np.abs(actual-np.asarray(reference)[:,None])))
    assert cis_error < 1e-5
    encoder = FederatedCentral()
    assert encoder.encoder(torch.from_numpy(actual)).shape == (2,128)
    # Execute the pinned author's NTXentLoss class alone, avoiding data loaders.
    tree = ast.parse((FED/'client.py').read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='NTXentLoss')
    namespace = dict(torch=torch,np=np)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(FED/'client.py'),'exec'),namespace)
    official = namespace['NTXentLoss'](types.SimpleNamespace(B=7,device='cpu'))
    a,b = torch.randn(7,128,dtype=torch.float64,requires_grad=True),torch.randn(7,128,dtype=torch.float64,requires_grad=True)
    left,right = official(a,b),fed_loss(a,b)
    loss_error = abs(float(left-right))
    official_grad = torch.autograd.grad(left,(a,b),retain_graph=True)
    own_grad = torch.autograd.grad(right,(a,b))
    gradient_error = max(float((x-y).abs().max()) for x,y in zip(official_grad,own_grad))
    assert loss_error < 1e-11 and gradient_error < 1e-11
    u = torch.randn(11,11,dtype=torch.complex128,requires_grad=True)
    theta = torch.randn(11,dtype=torch.float64,requires_grad=True)
    x = torch.randn(3,11,dtype=torch.complex128,requires_grad=True)
    q = torch.linalg.qr(u)[0]
    native = x@(q@torch.diag(torch.exp(1j*theta))@q.conj().T).T
    associated = ((x@q.conj())*torch.exp(1j*theta))@q.T
    qr_error = float((native-associated).abs().max())
    native_grad = torch.autograd.grad(native.abs().pow(4).sum(),(u,theta,x),retain_graph=True)
    associated_grad = torch.autograd.grad(associated.abs().pow(4).sum(),(u,theta,x))
    qr_gradient_error = max(float((a-b).abs().max()) for a,b in zip(native_grad,associated_grad))
    assert qr_error < 1e-11 and qr_gradient_error < 1e-10
    wave = build(dict(method='WaveMLP-LoRa-Unified'))
    out = logits(wave,dict(method='WaveMLP-LoRa-Unified'),raw)
    F.cross_entropy(out,torch.tensor([0,1])).backward()
    assert out.shape == (2,10) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in wave.parameters())
    write(EVIDENCE/'LORA_SUPPLEMENT_IMPLEMENTATION_CHECK.json',dict(status='PASS',time=now(),
          fed_CIS_shape=list(actual.shape),fed_CIS_scipy_error=cis_error,
          official_NTXent_value_error=loss_error,official_NTXent_gradient_error=gradient_error,
          ASK_full_QR_association_value_error=qr_error,ASK_full_QR_association_gradient_error=qr_gradient_error,
          Wave8192_output_shape=list(out.shape),Wave_all_filter_gradients_finite=True,
          source_only_adaptations=['Federated centralized unsupervised pretraining and source-label fine tuning; approximate channel simulator disclosed; no other client data',
                                   'Wave full8192 samples, native learned complex5level32tap filters and patch64/stride32/128width retained',
                                   'ASK paper8candidates and tau1; full QR retained, exact algebra association and parameter-versioned eval cache'],
          scientific_IQ_loaded=False,optimizer_updates=0,code_sha256={str(Path(__file__)):digest(__file__)}))


if __name__=='__main__':
    engineering()
