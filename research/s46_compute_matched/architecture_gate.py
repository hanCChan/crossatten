"""CPU/synthetic-only gate: no scientific waveforms, optimizer steps or fit scores."""
from pathlib import Path
import hashlib,io,json,platform
import numpy as np
import torch
from torch import nn
from model import ROOT,build,archived_build,shared_hash,geometry,stable_seed,convolution_macs,require_training_authorization

HERE=Path(__file__).resolve().parent
def state_hash(state):
    h=hashlib.sha256()
    for name,value in state.items():h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def footprint(tokenizer):
    tokenizer.eval()
    generator=torch.Generator().manual_seed(46001)
    inputs=(.1*torch.randn(1,32,8192,generator=generator)).requires_grad_()
    weights=torch.linspace(.1,1.,64)
    loss=(tokenizer(inputs)[:,:,1]*weights).sum()
    gradient=torch.autograd.grad(loss,inputs)[0]
    indices=(gradient.abs().amax(1)[0]>0).nonzero().flatten()
    return dict(first=int(indices.min()),last=int(indices.max()),positions=int(len(indices)),scope='shared-CNN feature positions; frozen BN; token index 1')

def settings(model):
    rows=[]
    for name,m in model.named_modules():
        if isinstance(m,nn.BatchNorm1d):rows.append(dict(name=name,type='BatchNorm1d',eps=m.eps,momentum=m.momentum,affine=m.affine,track_running_stats=m.track_running_stats))
        elif isinstance(m,nn.LayerNorm):rows.append(dict(name=name,type='LayerNorm',eps=m.eps,elementwise_affine=m.elementwise_affine,normalized_shape=list(m.normalized_shape)))
        elif isinstance(m,nn.LeakyReLU):rows.append(dict(name=name,type='LeakyReLU',negative_slope=m.negative_slope,inplace=m.inplace))
        elif isinstance(m,nn.Dropout):rows.append(dict(name=name,type='Dropout',p=m.p))
    return rows

def main():
    torch.set_num_threads(2)
    candidates=[];checks=[]
    old=json.loads((ROOT/'26-long-patch-control/registration.json').read_text(encoding='utf-8'))
    for fold in (0,1):
        for seed_id in (201,202,203):
            seed=stable_seed('P-H5x160',fold,seed_id)
            reference=archived_build('H0',seed).cpu()
            candidate=build(seed).cpu()
            a=shared_hash(reference);b=shared_hash(candidate);assert a==b
            geom=geometry(candidate);assert (geom['tokens'],geom['token_stride'],geom['cnn_receptive_field'],geom['first_token_center'])==(32,256,350,127.5)
            count=sum(p.numel() for p in candidate.parameters());base=sum(p.numel() for p in reference.parameters())
            rows=convolution_macs(candidate.net.embedder.cnn_stem.tokenize)
            macs=sum(r['macs'] for r in rows);base_macs=sum(r['macs'] for r in convolution_macs(reference.net.embedder.cnn_stem.tokenize))
            assert count==132070 and base==133690 and macs==42397696 and base_macs==42467328
            assert abs(count/base-1)<.02 and abs(macs/base_macs-1)<.02
            shared_state={k:v for k,v in reference.state_dict().items() if not k.startswith('net.embedder.cnn_stem.tokenize.')}
            assert all(torch.equal(v,candidate.state_dict()[k]) for k,v in shared_state.items())
            repeat=build(seed);assert state_hash(candidate.state_dict())==state_hash(repeat.state_dict())
            ref=next(r for r in old['references'] if r['arm']=='P0' and r['fold']==fold and r['seed']==seed_id)
            config_path=Path(ref['checkpoint']).parent/'config.json'
            pairing_path=config_path.with_name('pairing.json')
            archived_initial=None
            if config_path.exists():
                config=json.loads(config_path.read_text(encoding='utf-8'));assert config['data_seed']==seed
            if pairing_path.exists():
                archived_initial=json.loads(pairing_path.read_text(encoding='utf-8')).get('initial_shared_sha256')
                if archived_initial:assert archived_initial==a
            generator=torch.Generator().manual_seed(46002)
            inputs=torch.randn(2,2,8192,generator=generator)
            candidate.train();outputs=candidate(inputs)
            assert outputs.shape==(2,10) and torch.isfinite(outputs).all()
            nn.functional.cross_entropy(outputs,torch.tensor([0,1])).backward()
            absent=[n for n,p in candidate.named_parameters() if p.grad is None]
            assert not absent,absent
            assert all(torch.isfinite(p.grad).all() for p in candidate.parameters())
            assert candidate.net.embedder.cnn_stem.tokenize[0].weight.grad.abs().sum()>0
            candidate.eval()
            with torch.no_grad(): expected=candidate(inputs)
            stream=io.BytesIO();torch.save(candidate.state_dict(),stream);stream.seek(0)
            restored=build(seed).cpu();restored.load_state_dict(torch.load(stream,map_location='cpu',weights_only=True),strict=True);restored.eval()
            with torch.no_grad(): actual=restored(inputs)
            assert torch.equal(expected,actual)
            f_candidate=footprint(candidate.net.embedder.cnn_stem.tokenize);f_base=footprint(reference.net.embedder.cnn_stem.tokenize)
            assert f_candidate==f_base and f_base['first']==214 and f_base['last']==553 and f_base['positions']==340
            rank=int(torch.linalg.matrix_rank(candidate.net.embedder.cnn_stem.tokenize[-1].weight[:,:,0]).item())
            assert rank==56
            checks.append(dict(fold=fold,seed_id=seed_id,data_seed=seed,shared_initial_sha256=a,
                archived_reference_config_available=config_path.exists(),archived_initial_shared_sha256=archived_initial,
                archived_pairing_hash_source=str(pairing_path),initialization_hash_scope='s15_models.shared_hash: names and tensor bytes, excluding tokenizer, including MHA; S13 config hash uses a different scope and is not compared',
                shared_weights_equal=True,deterministic_initialization=True,logits_shape=[2,10],finite_gradients=True,
                all_parameters_participate=True,state_dict_restore_exact=True,synthetic_token_footprint=f_candidate,
                final_pointwise_rank=rank))
            if not candidates:candidates=[dict(params=count,tokenizer_params=sum(p.numel() for p in candidate.net.embedder.cnn_stem.tokenize.parameters()),
                tokenizer_conv_macs=macs,reference_params=base,reference_tokenizer_conv_macs=base_macs,
                parameter_difference_pct=100*(count/base-1),conv_mac_difference_pct=100*(macs/base_macs-1),
                convolution_layers=rows,geometry=geom,normalization_and_activation=settings(candidate))]
    guard=False
    try:require_training_authorization(dict(status='DRAFT_NOT_AUTHORIZED',author_confirmed=False))
    except PermissionError:guard=True
    assert guard
    record=dict(stage='S46',status='SYNTHETIC_ARCHITECTURE_CHECKS_PASS_NOT_TRAINING_AUTHORIZATION',client_date='2026-12-01',
        candidate=candidates[0],checks=checks,budget_shape_support_gate_pass=True,training_guard_denies_unconfirmed_protocol=True,
        scientific_limitations=['Last pointwise 56->64 map imposes a per-token affine rank cap of 56; HStem has no forced 56-dimensional final bottleneck.',
            'One tokenizer BN/GELU pair versus three; channel widths and grouping differ.',
            'Convolution MAC matching excludes BN/GELU/FFT, memory traffic, kernel dispatch, and measured latency.',
            'Nominal support uses frozen-BN convolution paths; global transforms prevent physical end-to-end locality claims.',
            'Synthetic state-dict recovery is verified; a full training/optimizer/CUDA-resume run has not been performed.'],
        formal_training_ready=False,author_confirmed=False,formal_fits=0,optimizer_steps=0,scientific_waveform_reads=0,
        scientific_dataset_inference=0,synthetic_model_gradient_checks=6,python=platform.python_version(),torch=torch.__version__,device='cpu',
        implementation_sha256=hashlib.sha256((HERE/'model.py').read_bytes()).hexdigest(),gate_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (HERE/'S46_ARCHITECTURE_GATE.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(f"S46 gate: 132070 parameters; 42397696 tokenizer conv MACs; 6 synthetic seed checks passed. Formal fits: 0. Forced rank cap: 56.",flush=True)

if __name__=='__main__':main()
