"""CPU validation of official stage-two weights, backbone transfer and nHSIC.

No training, no target IQ, no replacement of the historical LoRa recipe.
"""
from audit_common import *
import importlib
import importlib.util
import types
import numpy as np
import torch


def namespace(name,path):
    module=types.ModuleType(name)
    module.__path__=[str(path)]
    sys.modules[name]=module


def main():
    torch.set_num_threads(2)
    if 'timm' not in sys.modules:
        timm,layers=types.ModuleType('timm'),types.ModuleType('timm.layers')
        layers.trunc_normal_=torch.nn.init.trunc_normal_
        timm.layers=layers
        sys.modules['timm'],sys.modules['timm.layers']=timm,layers
    official=EXEC/'upstream/IB-RFF'
    previous=ROOT/'24-lora-external-audit/_upstream/BeechburgPieStar/IB-RFF/backbones'
    namespace('backbones',official/'backbones')
    native=importlib.import_module('backbones.FAN').FAN
    namespace('_s65_previous_fan',previous)
    local=importlib.import_module('_s65_previous_fan.FAN').FAN
    checkpoints={'ManyRx':'FAN_DSCNN_16_128_2.0_0.01_1_ManyRx_[1, 2]_test_round=0_seed=2023.pth','ManySig':'FAN_DSCNN_32_128_2.0_0.04_1_ManySig_[1, 2]_test_round=0_seed=2023.pth'}
    freeze=read(ROOT/'research/s55_wisig_hstem/evidence/S55_DATA_FREEZE.json')
    cells={}
    for dataset in checkpoints:
        split=freeze['splits'][f'{dataset}_f0_s7101']
        rx=split['source_rx'][0]
        cell=next(item for item in freeze['cells'] if (item['dataset'],item['rx'],item['day'])==(dataset,rx,1))
        if digest(cell['path'])!=cell['sha256']:
            raise ValueError('Frozen source cell changed')
        cells[dataset]=cell
    reg=dict(status='FROZEN_NATIVE_IBRFF_WEIGHT_VALIDATION',checkpoints={dataset:dict(path=str(official/'weights'/name),sha256=digest(official/'weights'/name)) for dataset,name in checkpoints.items()},source_cells=cells,policy='official run_all.sh stage-two fold0 checkpoints; first permitted source RX day1, all100/class frozen non-equalized signals; no target score selection',source_only=True,scientific_training=False)
    immutable(EVIDENCE/'IBRFF_NATIVE_WEIGHT_REGISTRATION.json',reg)
    records=[]
    compatibility=[]
    for dataset,name in checkpoints.items():
        # Trusted author checkpoints explicitly requested by the user; never load unknown files.
        model=torch.load(official/'weights'/name,map_location='cpu',weights_only=False).cpu().eval()
        if not isinstance(model,torch.nn.Module):
            raise ValueError('Unexpected official checkpoint format')
        for module in model.modules():
            if isinstance(module,torch.nn.GELU) and not hasattr(module,'approximate'):
                # Author PyTorch1.11 GELU used exact erf; modern Torch expects this attribute.
                module.approximate='none'
                compatibility.append(dict(checkpoint=name,attribute='GELU.approximate',value='none',reason='PyTorch1.11 exact GELU compatibility, weights unchanged'))
        replica=local(seq_len=256,in_chans=2,patch_size=16 if dataset=='ManyRx' else 32,embed_dim=128,mlp_ratio=2.0,num_classes=10 if dataset=='ManyRx' else 6,bottleneck_type='DSCNN',use_SAF=True,use_FAF=True).eval()
        replica.load_state_dict(model.state_dict(),strict=True)
        with np.load(cells[dataset]['path'],allow_pickle=False) as pack:
            x=torch.from_numpy(pack['x'].copy())
            y=pack['y'].copy()
        outputs=[]
        errors=[]
        with torch.inference_mode():
            for block in x.split(128):
                hidden,logits=model(block)
                hidden2,logits2=replica(block)
                errors.extend([float((hidden-hidden2).abs().max()),float((logits-logits2).abs().max())])
                outputs.append(logits.numpy())
        error=max(errors)
        if error>1e-6:
            raise ValueError('Official/previous backbone weight transfer differs')
        pred=np.concatenate(outputs).argmax(1)
        records.append(dict(dataset=dataset,method='IB-RFF',checkpoint=name,source_packets=len(y),source_accuracy_pct=100*float((pred==y).mean()),backbone_max_absolute_error=error,source_RX=cells[dataset]['rx'],checkpoint_sha256=digest(official/'weights'/name),qualification='author stage-two weights and backbone numerical validation; not a new original-protocol training run'))
    spec=importlib.util.spec_from_file_location('_s65_native_hsic',official/'utils/hsic.py')
    hsic=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hsic)
    sys.path.insert(0,str(ROOT/'lib'))
    from xa.paper_models import hsic_cca
    torch.manual_seed(65)
    x=torch.randn(16,128,requires_grad=True)
    y=torch.randn(16,512,requires_grad=True)
    a=hsic.hsic_normalized_cca(x,y)
    b=hsic_cca(x,y)
    ga=torch.autograd.grad(a,(x,y),retain_graph=True)
    gb=torch.autograd.grad(b,(x,y))
    value_error=float((a-b).abs().detach())
    gradient_error=max(float((first-second).abs().max()) for first,second in zip(ga,gb))
    if value_error>1e-4 or gradient_error>1e-4:
        raise ValueError('nHSIC value/gradient implementation mismatch')
    torch.manual_seed(66)
    long_model=native(seq_len=8192,in_chans=2,patch_size=512,embed_dim=128,mlp_ratio=2.0,num_classes=10,bottleneck_type='DSCNN',use_SAF=True,use_FAF=True).eval()
    with torch.inference_mode():
        hidden,logits=long_model(torch.randn(2,2,8192))
    assert logits.shape==(2,10) and torch.isfinite(logits).all()
    write_csv(RESULTS/'IBRFF_NATIVE_WEIGHT_VALIDATION.csv',records)
    write(EVIDENCE/'IBRFF_IMPLEMENTATION_CHECK.json',dict(status='PASS_AUTHOR_WEIGHTS_AND_OPERATORS',time=now(),representative_stage2_author_checkpoints=2,backbone_outputs_identical=True,HSIC_value_error=value_error,HSIC_gradient_error=gradient_error,LoRa_forward_logits_shape=list(logits.shape),LoRa_forward_hidden_shape=list(hidden.shape),LoRa_native_training_recipe_available_in_pinned_main=False,LoRa_training_quality_requires_separate_audit=True,native_training_repeated=False,target_IQ_access=False,qualification_limitation='author weights+source inference+operator evidence; full original-protocol score comparison and all historical convergence audits remain separate',checkpoint_records=records,checkpoint_runtime_compatibility=compatibility,official_log_files_sha256={str(path.relative_to(official)):digest(path) for path in (official/'logs').rglob('*.log')}))
    print(json.dumps(dict(records=records,HSIC_value_error=value_error,HSIC_gradient_error=gradient_error),ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
