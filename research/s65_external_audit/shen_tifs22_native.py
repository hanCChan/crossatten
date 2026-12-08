"""Native TIFS22 operators, independent of the historical 128-point TMC frontend.

Reference: gxhen/LoRa_RFFI, Openset_RFFI_TIFS, pinned in REFERENCES.json.
The benchmark adaptation changes source devices/split, never the triplet mechanism.
"""
from audit_common import *
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def cis(x):
    """Official boxcar256/hop128, no padding, round crop: [B,1,102,62]."""
    if x.ndim != 3 or x.shape[1] != 2:
        raise ValueError('Expected [packet, I/Q, time]')
    z = torch.complex(x[:, 0].double(), x[:, 1].double())
    power = z.abs().square().mean(-1, keepdim=True)
    if not torch.all(power > 0):
        raise ValueError('Zero-power packet requires explicit data review')
    z = z / power.sqrt()
    spectrum = torch.fft.fft(z.unfold(-1, 256, 128), dim=-1) / 256
    spectrum = torch.fft.fftshift(spectrum, dim=-1).transpose(1, 2)
    quotient = spectrum[:, :, 1:] / spectrum[:, :, :-1]
    value = torch.log10(quotient.abs().square())
    value = value[:, round(256 * .3):round(256 * .7)].float().unsqueeze(1)
    if not torch.isfinite(value).all():
        raise FloatingPointError('Nonfinite official CIS; do not silently change its formula')
    return value


class Residual(nn.Module):
    def __init__(self, cin, cout, projection=False):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.shortcut = nn.Conv2d(cin, cout, 1) if projection else None

    def forward(self, x):
        branch = self.conv2(F.relu(self.conv1(x)))
        return F.relu(branch + (self.shortcut(x) if self.shortcut is not None else x))


class Extractor(nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.stem = nn.Conv2d(1, 32, 7, stride=2)
        self.blocks = nn.Sequential(Residual(32, 32), Residual(32, 32), Residual(32, 64, True), Residual(64, 64))
        self.embedding = nn.Linear(25 * 15 * 64, 512)
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        if x.shape[1:] != (1, 102, 62):
            raise ValueError('TIFS22 must receive the native 102x62 CIS')
        x = F.relu(self.stem(F.pad(x, (2, 3, 2, 3))))
        x = F.avg_pool2d(self.blocks(x), 2)
        x = x.permute(0, 2, 3, 1).reshape(len(x), -1)
        x = self.embedding(x)
        # tf.math.l2_normalize clamps the squared norm, before taking sqrt.
        return x * torch.rsqrt(x.square().sum(1, keepdim=True).clamp_min(1e-12))


def triplet_loss(anchor, positive, negative, margin=.1):
    return ((anchor - positive).square().sum(1) - (anchor - negative).square().sum(1) + margin).clamp_min(0).mean()


def triplet_indices(labels, rng, batch=32):
    classes = np.unique(labels)
    pool = [np.flatnonzero(labels == label) for label in classes]
    a = rng.integers(len(classes), size=batch)
    n = (a + rng.integers(1, len(classes), size=batch)) % len(classes)
    choose = lambda values: np.array([rng.choice(pool[index]) for index in values], dtype=np.int64)
    return choose(a), choose(a), choose(n)


class KerasRMSprop(torch.optim.Optimizer):
    """TF2.6 non-momentum RMSprop, including epsilon placement."""
    def __init__(self, params, lr=.001, rho=.9, eps=1e-7):
        super().__init__(params, dict(lr=lr, rho=rho, eps=eps))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for parameter in group['params']:
                if parameter.grad is None:
                    continue
                state = self.state[parameter]
                if not state:
                    state['velocity'] = torch.zeros_like(parameter)
                velocity = state['velocity']
                velocity.mul_(group['rho']).addcmul_(parameter.grad, parameter.grad, value=1-group['rho'])
                parameter.addcdiv_(parameter.grad, velocity.sqrt().add(group['eps']), value=-group['lr'])
