"""Six-seed synthetic gate, including on-disk optimizer/CUDA/RNG recovery."""
from pathlib import Path
import copy,hashlib,json,os,random,time
import numpy as np
import torch
from torch import nn
from cm_lp_fr import ROOT,build_fr,archived_build,shared_hash,stable_seed,convolution_accounting,output_kernel_rank,gradient_support,require_formal_authorization
from access_policy import test_permissions
from xa.frontends import awgn

HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def cpu_state(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
def same(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b

def setup(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
    torch.use_deterministic_algorithms(True)

def recovery_check(seed,device,label):
    setup(seed);model=build_fr(seed).to(device).train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0005)
    order=torch.Generator(device=device).manual_seed(seed);noise=torch.Generator(device=device).manual_seed(seed+1)
    data=torch.randn(4,2,8192,generator=torch.Generator().manual_seed(460299)).to(device)
    labels=torch.tensor([0,1,2,3],device=device)
    def step(m,opt,og,ng):
        ids=torch.randperm(4,device=device,generator=og)[:2]
        x=awgn(data[ids],0,50,ng)
        signature=dict(python=random.random(),numpy=float(np.random.rand()),torch_cpu=torch.rand(3).tolist(),
                       torch_device=torch.rand(3,device=device).cpu().tolist(),order=ids.cpu().tolist(),
                       augmented_sha256=hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest())
        logits=m(x);loss=nn.functional.cross_entropy(logits,labels[ids])
        assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        opt.step();return signature,logits.detach().cpu(),float(loss.detach())
    step(model,optimizer,order,noise)
    state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),cpu_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],python_rng=random.getstate(),
        numpy_rng=np.random.get_state(),order_rng=order.get_state(),noise_rng=noise.get_state(),completed_synthetic_steps=1,
        stage='engineering_only',implementation_sha256=sha(HERE/'cm_lp_fr.py'))
    path=HERE/'scratch'/('resume_'+label+'.pt');path.parent.mkdir(exist_ok=True)
    tmp=path.with_suffix('.tmp');torch.save(state,tmp);os.replace(tmp,path)
    expected_sig,expected_logits,expected_loss=step(model,optimizer,order,noise)
    expected_model=cpu_state(model);expected_optimizer=copy.deepcopy(optimizer.state_dict())
    fresh=build_fr(seed).to(device).train();fresh_opt=torch.optim.AdamW(fresh.parameters(),lr=.001,weight_decay=.0005)
    # Perturb every RNG and construct fresh objects before restoring, ensuring a meaningful test.
    random.random();np.random.rand();torch.rand(7);torch.rand(7,device=device)
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    fresh.load_state_dict(checkpoint['model'],strict=True);fresh_opt.load_state_dict(checkpoint['optimizer'])
    fresh_order=torch.Generator(device=device);fresh_noise=torch.Generator(device=device)
    torch.set_rng_state(checkpoint['cpu_rng'].cpu())
    if checkpoint['cuda_rng']:torch.cuda.set_rng_state_all([v.cpu() for v in checkpoint['cuda_rng']])
    random.setstate(checkpoint['python_rng']);np.random.set_state(checkpoint['numpy_rng'])
    fresh_order.set_state(checkpoint['order_rng'].cpu());fresh_noise.set_state(checkpoint['noise_rng'].cpu())
    actual_sig,actual_logits,actual_loss=step(fresh,fresh_opt,fresh_order,fresh_noise)
    assert expected_sig==actual_sig and torch.equal(expected_logits,actual_logits) and expected_loss==actual_loss
    assert same(expected_model,cpu_state(fresh)) and same(expected_optimizer,fresh_opt.state_dict())
    assert list(expected_logits.shape)==[2,10]
    return dict(device=str(device),input_shape=[2,2,8192],logits_shape=list(expected_logits.shape),checkpoint_sha256=sha(path),checkpoint_bytes=path.stat().st_size,completed_step_restored=1,
        logits_exact=True,loss_exact=True,model_and_bn_buffers_exact=True,optimizer_state_exact=True,
        python_numpy_cpu_cuda_order_noise_streams_exact=True,synthetic_optimizer_updates=3,
        scope='Fresh model/optimizer/generator objects and disk checkpoint in same process; no OS crash/reboot claim')

def main():
    torch.set_num_threads(2);start=time.time();checks=[]
    gpu=torch.cuda.is_available();device=torch.device('cuda' if gpu else 'cpu')
    old=json.loads((ROOT/'26-long-patch-control/registration.json').read_text(encoding='utf-8'))
    for fold in (0,1):
        for sid in (201,202,203):
            seed=stable_seed('P-H5x160',fold,sid);reference=archived_build('H0',seed).cpu();candidate=build_fr(seed).cpu()
            assert shared_hash(candidate)==shared_hash(reference)
            repeat=build_fr(seed)
            assert same(cpu_state(candidate),cpu_state(repeat))
            ref=next(r for r in old['references'] if r['arm']=='P0' and r['fold']==fold and r['seed']==sid)
            pairing=Path(ref['checkpoint']).with_name('pairing.json');assert pairing.exists()
            archived_hash=json.loads(pairing.read_text(encoding='utf-8'))['initial_shared_sha256']
            assert archived_hash==shared_hash(candidate)
            params=sum(p.numel() for p in candidate.parameters());assert params==134190
            tokenparams=sum(p.numel() for p in candidate.net.embedder.cnn_stem.tokenize.parameters());assert tokenparams==87108
            mac=convolution_accounting(candidate.net.embedder.cnn_stem.tokenize);assert sum(r['macs'] for r in mac)==42467328
            rank=output_kernel_rank(candidate.net.embedder.cnn_stem.tokenize);assert rank['rank']==64
            support=gradient_support(candidate);assert support['ranges_inclusive']==[[214,373],[394,553]]
            full=gradient_support(candidate,True);assert full['ranges_inclusive']==[[209,378],[389,558]]
            dense=gradient_support(reference,True);assert dense['ranges_inclusive']==[[209,558]]
            g=torch.Generator().manual_seed(460204);sample=torch.randn(4,32,8192,generator=g)
            candidate.eval()
            with torch.no_grad():
                features=candidate.net.embedder.cnn_stem.tokenize(sample).transpose(1,2).reshape(-1,64).double()
                reference_features=reference.net.embedder.cnn_stem.tokenize(sample).transpose(1,2).reshape(-1,64).double()
            feature_rank=int(torch.linalg.matrix_rank(features-features.mean(0)));assert feature_rank==64
            reference_feature_rank=int(torch.linalg.matrix_rank(reference_features-reference_features.mean(0)));assert reference_feature_rank==64
            resume=recovery_check(seed,device,f'f{fold}_s{sid}')
            row=dict(fold=fold,seed_label=sid,data_seed=seed,whole_model_parameters=params,tokenizer_parameters=tokenparams,
                parameter_difference_pct=100*(params/133690-1),tokenizer_conv_macs=sum(r['macs'] for r in mac),
                conv_mac_difference_pct=0.,conv_layers=mac,shared_initial_sha256=shared_hash(candidate),
                archived_shared_initial_matches=True,deterministic_rebuild=True,long_projection_rank=rank,
                synthetic_token_feature_rank=feature_rank,synthetic_hstem_token_feature_rank=reference_feature_rank,cnn_output_support=support,cnn_input_support=full,
                hstem_cnn_input_support=dense,recovery=resume)
            checks.append(row);print(f'S46-B f{fold} s{sid}: params={params}; MAC=42467328; rank=64; disk resume exact on {device}',flush=True)
            del candidate,reference,repeat
            if gpu:torch.cuda.empty_cache()
    permission=test_permissions()
    try:require_formal_authorization(dict(status='DRAFT_NOT_AUTHORIZED',author_confirmed=False))
    except PermissionError:denied=True
    else:denied=False
    assert denied
    result=dict(stage='S46-B',client_date='2026-12-01',status='ENGINEERING_PASS_CANDIDATE_FOR_AUTHOR_REVIEW_NOT_TRAINING_AUTHORIZATION',
        candidate='CM-LP-FR',unique_architectures_tested=1,checks=checks,permission_gate=permission,
        nominal_support=dict(span=350,stride=256,center=127.5,nominal_adjacent_overlap=94),
        sparse_support=dict(long_kernel_active_taps=320,long_kernel_span=340,missing_middle_taps=20,
            cnn_input_active_positions=340,cnn_input_span=350,remaining_middle_gap=10),
        tokenizer_bn_gelu_pairs=1,formal_fits=0,scientific_model_inference=0,scientific_waveform_reads=0,
        synthetic_optimizer_updates=sum(r['recovery']['synthetic_optimizer_updates'] for r in checks),
        cuda_resume_verified=gpu,os_process_restart_verified=False,formal_training_authorized=False,
        training_guard_denies_draft=denied,torch=torch.__version__,cuda_runtime=torch.version.cuda,
        device=torch.cuda.get_device_name(0) if gpu else 'cpu',elapsed_seconds=round(time.time()-start,3),
        code_sha256={p.name:sha(p) for p in HERE.glob('*.py')},
        limitations=['20 omitted long-kernel taps leave a ten-position gap after the shared CNN; same span is not identical coverage.',
            'One BN/GELU pair versus three; widths, grouping, final mixing and summation differ.',
            'Initialized matrix/full synthetic feature rank do not prove learned feature rank or matched capacity.',
            'Conv MAC equivalence excludes activations, normalization, FFT, adds, memory and latency.'])
    (HERE/'S46B_ENGINEERING_GATE.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')

if __name__=='__main__':main()
