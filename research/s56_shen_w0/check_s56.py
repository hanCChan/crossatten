"""Source-data-free architecture, recovery, calibration and permission checks."""
from train_s56 import *
from data_s56 import check_role

def main():
    PUB.mkdir(parents=True,exist_ok=True);EXEC.mkdir(parents=True,exist_ok=True)
    frozen=read(FREEZE);initial=[]
    for fold in (0,1):
        for seed in SEEDS:
            s=data_seed(fold,seed);model=build(s)
            ref=next(r for r in frozen['references'] if (r['fold'],r['seed'])==(fold,seed))
            cfg=read(Path(ref['checkpoint']).parent/'config.json')
            assert historical_shared_sha(model)==cfg['initial_shared_sha256']
            original=build(s);assert all(torch.equal(v,original.state_dict()[k]) for k,v in model.state_dict().items())
            model.load_state_dict(torch.load(ref['checkpoint'],map_location='cpu',weights_only=True),strict=True)
            conv=[dict(in_channels=m.in_channels,out_channels=m.out_channels,kernel=m.kernel_size[0],stride=m.stride[0],padding=m.padding[0])
                for m in model.net.embedder.cnn_stem.tokenize if isinstance(m,torch.nn.Conv1d)]
            assert [(r['kernel'],r['stride']) for r in conv]==[(8,4),(8,4),(8,4),(4,4)]
            assert [type(b).__name__ for b in model.net.encoder.blocks]==['PlainMHA','PlainMHA']
            initial.append(dict(fold=fold,seed=seed,original_checkpoint_strict_load=True,
                shared_initial_matches_original=True,four_stage_convolutions=conv,parameters=133690))
            del model,original
    job=dict(data_seed=data_seed(0,201));model,opt,scheduler,order,shadow=initialize(job)
    x=torch.randn(8,2,8192,device='cuda');y=torch.arange(8,device='cuda')%10
    step_epoch(model,opt,order,x,y,shadow,batch=4)
    before=cpu_state(model);ema=cpu_state(shadow);rng=rng_state(order)
    candidate,proof=calibrated_ema_candidate(shadow,x.split(4),role='fit_train')
    assert proof['samples']==8 and proof['batches']==2
    assert all(torch.equal(v,before[k]) for k,v in cpu_state(model).items())
    assert all(torch.equal(v,ema[k]) for k,v in cpu_state(shadow).items())
    assert torch.equal(rng['cpu'],rng_state(order)['cpu']) and all(torch.equal(a,b) for a,b in zip(rng['cuda'],rng_state(order)['cuda']))
    path=EXEC/'synthetic_resume.pt'
    atomic_torch(path,dict(model=cpu_state(model),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),shadow=cpu_state(shadow),rng=rng_state(order)))
    loss=step_epoch(model,opt,order,x,y,shadow,batch=4);expected=cpu_state(model);ema=cpu_state(shadow)
    saved=torch.load(path,map_location='cpu',weights_only=True)
    model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
    shadow.load_state_dict(saved['shadow']);restore_rng(saved['rng'],order)
    assert step_epoch(model,opt,order,x,y,shadow,batch=4)==loss
    assert all(torch.equal(v,expected[k]) for k,v in cpu_state(model).items())
    assert all(torch.equal(v,ema[k]) for k,v in cpu_state(shadow).items())
    negative=0
    for fold in (0,1):
        for rx,role,sealed in ((PROTOCOL['folds'][fold]['dev_val'][0],'fit',False),
            (PROTOCOL['folds'][fold]['dev_val'][0],'target',False),
            *[(rx,'fit',False) for rx in PROTOCOL['confirm_receivers']+PROTOCOL['blind_receivers_never_open']]):
            try:check_role(fold,rx,role,sealed)
            except PermissionError:negative+=1
            else:raise AssertionError('Illegal RX access was permitted')
    logits=torch.tensor([[0.,0.],[0.,0.],[10.,0.]],device='cuda')
    actual=rx_ce(logits,torch.tensor([0,0,1],device='cuda'),torch.tensor([0,0,1],device='cuda'))
    assert abs(actual-(math.log(2)+10+math.log1p(math.exp(-10)))/2)<1e-6
    paths=set(HERE.glob('*.py'))
    for module in list(sys.modules.values()):
        value=getattr(module,'__file__',None)
        if value:
            p=Path(value).resolve()
            if p.suffix=='.py' and p.is_relative_to(ROOT) and p.is_file():paths.add(p)
    write(PUB/'S56_ENTRY_CHECK.json',dict(status='PASS_SYNTHETIC',original_architecture_checks=initial,
        full_optimizer_EMA_RNG_recovery_exact=True,BN_fit_only_preserves_student_EMA_RNG=True,
        RX_equal_CE_closed_form=True,negative_role_checks=negative,scientific_fit_runs=0,
        code_sha256={str(p.resolve()):digest(p) for p in sorted(paths)}))
    print('S56 architecture, six initializations, EMA recovery, BN and role gates PASS',flush=True)

if __name__=='__main__':main()
