"""The single user-specified S46 candidate; no data loader or training entrypoint."""
from pathlib import Path
import sys
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[2]
for directory in ('lib','13-mixer-cfo-mechanisms','15-hstem-attribution','21-hstem-mechanisms','26-long-patch-control'):
    sys.path.insert(0,str(ROOT/directory))
from s26_models import build as archived_build
from s21_models import shared_hash,geometry
from xa.train import stable_seed

class ComputeMatchedLongPatch(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv1d(32,76,1),nn.BatchNorm1d(76),nn.GELU(),
            nn.Conv1d(76,32,1),
            nn.Conv1d(32,56,340,stride=256,padding=42,groups=8),
            nn.Conv1d(56,64,1))

def build(seed):
    model=archived_build('P0',seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(stable_seed('S46-ComputeMatchedLP',seed))
        model.net.embedder.cnn_stem.tokenize=ComputeMatchedLongPatch()
    return model

def convolution_macs(module,length=8192):
    rows=[]
    for name,layer in module.named_modules():
        if not isinstance(layer,nn.Conv1d):continue
        kernel,stride,pad,dilation=(getattr(layer,k)[0] for k in ('kernel_size','stride','padding','dilation'))
        output=(length+2*pad-dilation*(kernel-1)-1)//stride+1
        macs=output*layer.out_channels*(layer.in_channels//layer.groups)*kernel
        rows.append(dict(layer=name,input_length=length,output_length=output,input_channels=layer.in_channels,
                         output_channels=layer.out_channels,kernel=kernel,stride=stride,padding=pad,groups=layer.groups,macs=macs))
        length=output
    return rows

def require_training_authorization(registration):
    if not registration.get('author_confirmed',False) or registration.get('status')!='FROZEN_AUTHORIZED':
        raise PermissionError('The user-supplied first-round scope permits audit and synthetic architecture checks only; no formal training is authorized.')

