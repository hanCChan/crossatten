"""Reuse unchanged WiSig HStem/MHA; one data-free matched FR and direct LP."""
import os,sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from s55_common import *
for name in ('lib','13-mixer-cfo-mechanisms','17-rx-distortion'):
    sys.path.insert(0,str(ROOT/name))
import torch
from torch import nn
from torch.nn import functional as F
from s17_models import build as historical_build
from xa.frontends import rms_normalize
from xa.explore_models import frequency_views
from wifi import phase

class FullRank(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Conv1d(32,68,1),nn.BatchNorm1d(68),nn.GELU(),nn.Conv1d(68,32,1),
            nn.Conv1d(32,64,22,stride=8,padding=7,groups=2),nn.BatchNorm1d(64),nn.GELU(),
            nn.Conv1d(64,64,1),nn.BatchNorm1d(64),nn.GELU(),nn.Conv1d(64,64,1))

class LongPatch(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Sequential(nn.Conv1d(32,64,22,stride=8,padding=7,groups=2),nn.BatchNorm1d(64),nn.GELU())
        self.per_token=nn.Sequential(nn.Conv1d(64,98,1),nn.GELU(),nn.Conv1d(98,64,1))
    def forward(self,x):
        h=self.project(x);return h+self.per_token(h)

class FeatureModel(nn.Module):
    def __init__(self,dataset,method,seed):
        super().__init__()
        self.net=historical_build(dataset,seed)
        if method!=METHODS[0]:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed+55200)
                self.net.frequency.tokenize=FullRank() if method==METHODS[1] else LongPatch()
    def forward(self,features):
        net=self.net
        h=net.pre_ln(net.encoder.prepare_tokens(net.frequency(features)))
        for block in net.encoder.blocks:h=block(h)
        return net.classifier(net.encoder.final_norm(h).mean(1))

def build(dataset,method,seed):
    if dataset not in ('ManyRx','ManySig') or method not in METHODS:raise ValueError('Unregistered architecture')
    return FeatureModel(dataset,method,seed)

def features(x):
    # Exactly the existing WiSigModel.tokens -> WiSigModel.features sequence.
    return phase.phase_features_from_base(frequency_views(rms_normalize(rms_normalize(x))),'first')

def shared_hash(model):
    h=sha256()
    for name,value in model.state_dict().items():
        if not name.startswith('net.frequency.tokenize.'):
            h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def conv_macs(module,channels):
    rows=[];hooks=[]
    def hook(name):
        def get(layer,args,out):
            rows.append(dict(layer=name,macs=int(out.shape[-1]*layer.out_channels*(layer.in_channels//layer.groups)*layer.kernel_size[0]),
                input_length=args[0].shape[-1],output_length=out.shape[-1],kernel=layer.kernel_size[0],groups=layer.groups))
        return get
    for name,layer in module.named_modules():
        if isinstance(layer,nn.Conv1d):hooks.append(layer.register_forward_hook(hook(name)))
    module.eval()
    with torch.no_grad():out=module(torch.zeros(1,channels,256))
    for h in hooks:h.remove()
    assert out.shape[-2:]==(64,32)
    return rows
