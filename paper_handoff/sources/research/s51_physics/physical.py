"""Physical interventions on raw paired IQ, before any model preprocessing."""
from pathlib import Path
import os
import sys
import math

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research/s50_osu_ma"))

import torch
from torch.nn import functional as F
from run_experiment import ARMS, MA, Channel, spectrum, awgn
from xa.frontends import band_limit

FS = 1_000_000
STRESS = ("cfo_-100", "cfo_100", "phase_-90", "phase_90", "timing_-0.5", "timing_0.5", "channel")
SWEEP = ("clean", *(f"cfo_{hz}" for hz in (-200,-100,-50,-25,25,50,100,200)),
         *(f"phase_{deg}" for deg in (-90,45,90,180)), "timing_-0.5", "timing_0.5",
         "multipath", "channel", "common_125k")
TAPS = 8


def complex_iq(x):
    return torch.complex(x[:,0], x[:,1])


def channels(z):
    return torch.stack((z.real, z.imag), dim=1)


def generator(seed):
    return torch.Generator(device="cuda").manual_seed(seed)


def rotate(x, hz, radians):
    time = torch.arange(x.shape[-1], device=x.device) * (2 * math.pi / FS)
    theta = time * hz + radians
    return channels(complex_iq(x) * torch.polar(torch.ones_like(theta), theta))


def augmented_views(x, arm, bound, channel, rngs):
    batch = torch.cat((x, x))
    # Each component has a separate reproducible stream, shared across strategies.
    oscillation, propagation, gaussian = rngs
    if arm != "A0":
        hz = (2*torch.rand((len(batch),1), device=x.device, generator=oscillation)-1)*bound
        phase = (2*torch.rand((len(batch),1), device=x.device, generator=oscillation)-1)*math.pi
        batch = rotate(batch, hz, phase)
    if arm in ("A2", "A3"):
        # The original Channel includes independent 10--40 dB noise on every view.
        # A 50% branch mixture preserves legacy 0--50 dB AWGN without stacking noise.
        use = torch.rand(len(batch), device=x.device, generator=propagation) < .5
        ordinary = awgn(batch, 0, 50, gaussian)
        if use.any():
            ordinary[use] = channels(channel(complex_iq(batch[use]), propagation))
        return ordinary
    return awgn(batch, 0, 50, gaussian)


def fractional(x, edge, delta):
    # Reconstruct x[n-delta] using a Lanczos-windowed sinc and real neighboring samples.
    padded = torch.cat((edge[:,:,:TAPS], x, edge[:,:,TAPS:]), dim=-1)
    offsets = torch.arange(-TAPS,TAPS+1,device=x.device,dtype=x.dtype)
    disp = offsets + delta
    kernel = torch.sinc(disp)*torch.sinc(disp/TAPS)*(disp.abs()<TAPS)
    kernel = (kernel / kernel.sum()).view(1,1,-1).expand(2,1,-1).contiguous()
    return F.conv1d(padded,kernel,groups=2)


def intervene(x, kind, edge, channel, rng):
    if kind == "clean":
        return x
    if kind.startswith("cfo_"):
        return rotate(x, float(kind.split("_")[1]), 0.)
    if kind.startswith("phase_"):
        return rotate(x, 0., math.radians(float(kind.split("_")[1])))
    if kind.startswith("timing_"):
        return fractional(x, edge, float(kind.split("_")[1]))
    if kind == "channel":
        return channels(channel(complex_iq(x), rng))
    if kind == "multipath":
        # Fixed two-path frequency-selective stress, no added noise, no wraparound.
        delayed = torch.cat((edge[:,:,TAPS-2:TAPS], x[:,:,:-2]), dim=-1)
        return channels(complex_iq(x) + complex(0.,.65)*complex_iq(delayed))
    if kind == "common_125k":
        return band_limit(x, 62500.)
    raise ValueError(kind)


def logits_features(model, arm, iq):
    if arm == MA:
        return model(spectrum(complex_iq(iq)))
    # Capture precisely the input to the existing classification head, retaining autograd.
    pooled = []
    handle = model.net.classifier.register_forward_pre_hook(lambda module, args: pooled.append(args[0]))
    try:
        logits = model(iq)
    finally:
        handle.remove()
    if len(pooled) != 1 or pooled[0].shape != (len(iq),64):
        raise ValueError("Expected one 64-dimensional pooled feature per packet")
    return logits, pooled[0]


def centroids(z, y):
    return torch.stack([z[y == k].mean(0) for k in range(10)])

