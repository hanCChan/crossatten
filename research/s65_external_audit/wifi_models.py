"""Unmodified official ASKNet/WaveMLP cores with explicit paper configurations."""
from audit_common import *
import ast
import importlib.util
import importlib
import types
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ASK=EXEC/'upstream/ASKNet-RFF'
WAVE=ROOT/'external/WaveMLP-RFF'


def load(path,name):
    if name in sys.modules:
        return sys.modules[name]
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def ask_module():
    return load(ASK/'WiSig/backbones/PatchNet.py','_s65_native_ask')


def wave_module():
    name='_s65_native_wave'
    if name not in sys.modules:
        package=types.ModuleType(name)
        package.__path__=[str(WAVE/'backbones')]
        sys.modules[name]=package
    module=importlib.import_module(name+'.MyModel')
    # Upstream omitted F in a length-padding branch. No source-file edit and no
    # effect on the even256 native input; preserve the mathematical padding.
    importlib.import_module(name+'.WaveletOperator').F=F
    return module


def build(job):
    classes=10 if job['dataset']=='ManyRx' else 6
    if job['method'].startswith('ASKNet'):
        return ask_module().PatchNet(L=256,candidates=[8,16,24,32,48,64],patch_size=64,embed_dim=128,mlp_ratio=2.,num_classes=classes)
    if job['method'].startswith('WaveMLP'):
        levels,kernel=(4,16) if job['dataset']=='ManySig' else (5,32)
        return wave_module().MyModel(seq_len=256,in_chans=2,patch_size=64,stride=32,embed_dim=128,num_classes=classes,mlp_ratio=2.,dr=.5,use_wavelet=True,wavelet_levels=levels,wavelet_kernel_size=kernel,wavelet_init='randn',wavelet_learnable=True)
    raise ValueError('Unknown official WiSig model')


def logits(model,job,x):
    result=model(x)
    return result[0] if job['method'].startswith('WaveMLP') else result


def native_ask_functions():
    """Extract only pure training helpers; never import the author's data loader."""
    names={'_to_device','train_epoch','evaluate_epoch','get_k_stats'}
    path=ASK/'WiSig/main.py'
    tree=ast.parse(path.read_text(encoding='utf8'))
    nodes=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
    namespace=dict(torch=torch,nn=nn,np=np)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return types.SimpleNamespace(**{name:namespace[name] for name in names})
