"""Check the single WiSig control design on synthetic inputs only."""
from baseline_s55 import *
import copy

def check():
    PUB.mkdir(parents=True,exist_ok=True);EXEC.mkdir(parents=True,exist_ok=True)
    rows=[]
    for dataset in ('ManyRx','ManySig'):
        for method in METHODS:
            setup(7101);m=build(dataset,method,7101)
            count=sum(p.numel() for p in m.parameters())
            macs=conv_macs(m.net.frequency.tokenize,32)
            module=copy.deepcopy(m.net.frequency).eval()
            x=torch.randn(1,5,256,requires_grad=True)
            y=module(x)
            grad=torch.autograd.grad(y[0,16].sum(),x)[0]
            support=torch.where(grad.abs().amax(1)[0]>0)[0]
            assert y.shape==(1,32,64) and len(support)==32
            assert (int(support[0]),int(support[-1]))==(116,147)
            del module,x,y,grad
            m=m.cuda();opt=torch.optim.Adam(m.parameters(),lr=.001,weight_decay=.001)
            order=torch.Generator(device='cuda').manual_seed(7101)
            raw=torch.randn(8,2,256,device='cuda');ft=features(raw)
            labels=torch.arange(8,device='cuda')%(10 if dataset=='ManyRx' else 6)
            if method==METHODS[0]:
                m.eval();assert torch.equal(m(ft),m.net(raw))
            def step():
                m.train();ids=torch.randperm(len(labels),generator=order,device='cuda')
                loss=F.cross_entropy(m(ft[ids]),labels[ids]);opt.zero_grad(set_to_none=True);loss.backward()
                assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
                opt.step();return float(loss)
            first=step()
            snapshot=EXEC/f'technical_{dataset}_{method}.pt'
            atomic_torch(snapshot,dict(model=cpu_state(m),optimizer=opt.state_dict(),rng=rng_state(order)))
            expected_loss=step();expected=cpu_state(m)
            saved=torch.load(snapshot,map_location='cpu',weights_only=True)
            m.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);restore_rng(saved['rng'],order)
            actual_loss=step();assert actual_loss==expected_loss
            assert all(torch.equal(v,expected[k]) for k,v in cpu_state(m).items())
            row=dict(dataset=dataset,method=method,parameters=count,tokenizer_conv_macs=sum(r['macs'] for r in macs),
                shared_initial_sha256=shared_hash(build(dataset,method,7101)),feature_shape=[5,256],tokens=[32,64],
                support_positions=[116,147],gradient_support_size=32,finite_gradients=True,resume_bit_exact=True,
                native_hstem_forward_equal=True if method==METHODS[0] else None,layers=macs)
            if method==METHODS[1]:
                t=m.net.frequency.tokenize.cpu()
                pre=t[3].weight.detach().double()[...,0]@t[0].weight.detach().double()[...,0]
                post=t[10].weight.detach().double()[...,0]@t[7].weight.detach().double()[...,0]
                kernel=torch.zeros(64,32,22,dtype=torch.float64)
                for g in range(2):kernel[g*32:(g+1)*32,g*16:(g+1)*16,:]=t[4].weight.detach().double()[g*32:(g+1)*32]
                effective=torch.stack([post@kernel[:,:,tap]@pre for tap in range(22)],2).flatten(1)
                row['initialized_linear_skeleton_rank']=int(torch.linalg.matrix_rank(effective));assert row['initialized_linear_skeleton_rank']==64
                row['rank_scope']='Initialized pre/long/post linear skeleton; not learned nonlinear feature rank'
            rows.append(row)
            print('S55 synthetic',dataset,method,'parameters',count,'MACs',row['tokenizer_conv_macs'],flush=True)
            del m,opt,saved,expected,raw,ft,labels;torch.cuda.empty_cache()
        group=[r for r in rows if r['dataset']==dataset]
        assert len(set(r['shared_initial_sha256'] for r in group))==1
        assert group[0]['tokenizer_conv_macs']==group[1]['tokenizer_conv_macs']==2097152
        assert [r['parameters'] for r in group]==([82426,82838,82508] if dataset=='ManyRx' else [82166,82578,82248])
    for seed in SEEDS:
        for dataset in ('ManyRx','ManySig'):
            hashes=[shared_hash(build(dataset,m,seed)) for m in METHODS];assert len(set(hashes))==1
    bindings={str(Path(__file__).resolve()):digest(Path(__file__))}
    for module in list(sys.modules.values()):
        filename=getattr(module,'__file__',None)
        if filename:
            p=Path(filename).resolve()
            if p.is_relative_to(ROOT) and p.suffix=='.py' and p.exists():bindings[str(p)]=digest(p)
    write(PUB/'S55_ENGINEERING.json',dict(status='PASS_SYNTHETIC',models=rows,code_sha256=bindings,
        torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),formal_training_stages=0,
        numeric_mode='FP32, both TF32 flags disabled',historical_hstem_commit='af07da28c0901522c2fdd65180d78ab64b1f84d1'))

if __name__=='__main__':check()
