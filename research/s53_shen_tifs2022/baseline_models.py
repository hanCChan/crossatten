"""Reuse audited S51/S24 models and the pinned WaveMLP source."""
from pathlib import Path
import sys
import importlib.util
import json
import types

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"research/s51_physics"))
from physical import torch, F, ARMS as CORE, MA, Channel, augmented_views, generator
from run_experiment import build as core_build, logits as core_logits, pair_views
from siamese import pair_loss,spectrum
from xa.paper_models import UpstreamPipeline

sys.path.insert(0,str(ROOT/"24-lora-external-audit"))
S24=ROOT/"24-lora-external-audit/phase2/models.py"
spec=importlib.util.spec_from_file_location("_s53_s24_models",S24)
s24=importlib.util.module_from_spec(spec)
spec.loader.exec_module(s24)

METHODS=(*CORE[:3],MA,"Shen-CIS-CE","FAN-stage1","IB-RFF-stage2","WaveMLP-adapted","ASKNet-LoRa")


def normalize(x):
    power=(x[:,0].square()+x[:,1].square()).mean(-1).clamp_min(1e-12)
    return x/power.sqrt()[:,None,None]


def build(method,seed):
    if method in CORE:
        return core_build(method,seed)
    torch.manual_seed(seed)
    if method=="Shen-CIS-CE":
        return s24.build("ce")
    if method in ("FAN-stage1","IB-RFF-stage2"):
        # The existing adapter provides the original timm initializer if timm is absent.
        from xa.paper_models import upstream_module
        if "timm" not in sys.modules:
            timm,layers=types.ModuleType("timm"),types.ModuleType("timm.layers")
            layers.trunc_normal_=torch.nn.init.trunc_normal_
            timm.layers=layers
            sys.modules["timm"],sys.modules["timm.layers"]=timm,layers
        return s24.build("fan")
    if method=="WaveMLP-adapted":
        return UpstreamPipeline(dict(method="WaveMLP",length=8192,num_classes=10,sample_rate=1e6,
             input_fmax=None,patch_size=2048,stride=1024,wavelet_levels=10,wavelet_kernel_size=32))
    if method=="ASKNet-LoRa":
        return s24.build("ask")
    raise ValueError(method)


def forward(model,method,x,epoch=200):
    if method in CORE:
        return core_logits(model,method,x),None
    if method in ("FAN-stage1","IB-RFF-stage2"):
        hidden,logits=model(normalize(x))
        return logits,hidden
    if method=="WaveMLP-adapted":
        return model(x),None
    if method=="ASKNet-LoRa":
        logits=model(normalize(x),tau=5.+(.1-5.)*min(epoch/200,1.))
        return logits,None
    return model(x),None


def recipe(method):
    if method in CORE[:3]:
        return dict(epochs=200,batch=64,optimizer="AdamW",lr=.001,weight_decay=.0005,
                    schedule="5 epoch warmup then cosine",patience=None,augmentation="frozen A2 two views",loss="mean CE")
    if method==MA:
        return dict(epochs=160,batch=32,optimizer="Adam",lr=.0003,weight_decay=0.,
                    schedule="halve after 10 stale validation epochs",patience=30,
                    augmentation="native same-packet Channel pairs",loss="CE + NT-Xent, temperature 0.05")
    if method=="Shen-CIS-CE":
        return dict(epochs=500,batch=64,optimizer="SGD",momentum=.9,lr=.001,weight_decay=0.,
                    schedule="plateau factor0.2 patience10 minlr1e-6",patience=20,
                    augmentation="AWGN 0-49 dB, one fixed source-validation AWGN realization",loss="CE")
    return dict(epochs=200,batch=128,optimizer="Adam",lr=.001,weight_decay=0.,
                schedule="plateau factor0.1 patience5 minlr1e-6",patience=20 if method=="ASKNet-LoRa" else 10,
                augmentation="native RMS preprocessing",loss="CE + 0.004 original normalized HSIC" if method=="IB-RFF-stage2" else "CE",
                initialization="own source-only FAN-stage1 best checkpoint" if method=="IB-RFF-stage2" else "random")
