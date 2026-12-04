"""Exercise actual W0 EMA training/recovery and role gates on synthetic data."""
from train_s55 import *
from data_s55 import cell

def check():
    rows=[]
    for method in METHODS:
        template=build('ManyRx',method,7101)
        job=dict(dataset='ManyRx',method=method,seed=7101,fold=0,parameters=sum(p.numel() for p in template.parameters()),shared_initial_sha256=shared_hash(template))
        del template
        model,opt,scheduler,order,shadow=initialize(job)
        x=torch.randn((12,5,256),device='cuda');y=torch.arange(12,device='cuda')%10
        step_epoch(model,opt,order,x,y,shadow)
        student_before=cpu_state(model);ema_before=cpu_state(shadow)
        candidate,proof=calibrated_ema_candidate(shadow,x.split(8),role='fit_train')
        assert proof['samples']==12 and proof['batches']==2
        assert all(torch.equal(v,student_before[k]) for k,v in cpu_state(model).items())
        assert all(torch.equal(v,ema_before[k]) for k,v in cpu_state(shadow).items())
        path=EXEC/('entry_'+method+'.pt')
        atomic_torch(path,dict(model=cpu_state(model),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),shadow=cpu_state(shadow),rng=rng_state(order)))
        expected_loss=step_epoch(model,opt,order,x,y,shadow);expected=cpu_state(model);expected_ema=cpu_state(shadow)
        saved=torch.load(path,map_location='cpu',weights_only=True)
        model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
        shadow.load_state_dict(saved['shadow']);restore_rng(saved['rng'],order)
        assert step_epoch(model,opt,order,x,y,shadow)==expected_loss
        assert all(torch.equal(v,expected[k]) for k,v in cpu_state(model).items())
        assert all(torch.equal(v,expected_ema[k]) for k,v in cpu_state(shadow).items())
        rows.append(dict(method=method,actual_training_entry_pass=True,full_ema_optimizer_rng_resume_exact=True,fit_only_bn_candidate_preserves_training_state=True))
        del model,opt,shadow,saved,candidate;torch.cuda.empty_cache()
    for dataset in ('ManyRx','ManySig'):
        from xa.wisig import receivers
        for fold in range(4):
            source,held=receivers(dataset,fold)
            for rx,day,purpose,sealchecked in ((held[0],1,'fit',False),(source[0],3,'fit',False),(held[0],1,'target',True)):
                try:cell(dataset,rx,day,purpose,fold,seal_checked=sealchecked)
                except PermissionError:pass
                else:raise AssertionError('Data access gate unexpectedly open')
    logits=torch.tensor([[0.,0.],[0.,0.],[10.,0.]],device='cuda');y=torch.tensor([0,0,1],device='cuda');rx=torch.tensor([0,0,1],device='cuda')
    expected=(math.log(2)+10+math.log1p(math.exp(-10)))/2
    assert abs(rx_ce(logits,y,rx)-expected)<1e-6
    names=('entry_check_s55.py','train_s55.py','data_s55.py','baseline_s55.py','s55_common.py','ema_kernels.py')
    write(PUB/'S55_ENTRY_CHECK.json',dict(status='PASS_SYNTHETIC',models=rows,source_target_role_guards=True,
        target_gate_closed_before_72_model_seal=True,rx_equal_ce_closed_form_verified=True,formal_fits=0,
        code_sha256={name:digest(HERE/name) for name in names}))
    print('S55 actual EMA entry, full recovery, RX-CE and data gates PASS',flush=True)

if __name__=='__main__':check()
