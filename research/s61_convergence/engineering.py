"""Synthetic architecture, stochastic-stream and fit-path checks; no target IQ."""
from c61_common import *
import core_models as cm,engine as e
from core_models import torch,np,F
import tempfile,copy
from unittest.mock import patch


def run():
    cm.setup(61061);torch.set_num_threads(2);records=[]
    # CPU model checks do not compete with S60 inference timing on the GPU.
    for depth in (2,3,4,5):
        for dataset,length in [('TMC',8192),('ManyRx',256),('ManySig',256)]:
            c=cm.configuration(depth)
            for control in (False,True):
                m=cm.build(c,101,dataset,control).eval();x=torch.randn(2,2,length)
                out=m(x);assert out.shape==(2,6 if dataset=='ManySig' else 10) and torch.isfinite(out).all()
                if dataset=='TMC' and not control:assert cm.state_sha(m)==cm.state_sha(cm.s.build('H'+str(depth),101))
                if dataset!='TMC' and control:
                    accounting=m.feature_model.net.frequency.tokenize.accounting
                    assert abs(accounting['relative_MAC_error'])<.01
                records.append(dict(depth=depth,dataset=dataset,control=control,parameters=sum(p.numel() for p in m.parameters()),shape=list(out.shape)))
    from converge import VARIANTS
    for depth in (2,3,4,5):
        for name,change in VARIANTS.items():
            c=cm.configuration(depth,**change);m=cm.build(c,101).train();x=torch.randn(2,2,8192);out=m(x)
            assert out.shape==(2,10)
            F.cross_entropy(out,torch.tensor([0,1])).backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)
    # Exact original A2 streams, including continuation across consecutive minibatches.
    from physical import augmented_views,Channel
    x=torch.randn(4,2,8192,device='cuda');seed=61061
    native=[cm.s.generator(cm.s.stable_seed('S51-view',seed,1,n)) for n in range(3)]
    current=[cm.s.generator(cm.s.stable_seed('S51-view',seed,1,n)) for n in range(3)]
    for _ in range(2):
        expected=augmented_views(x,'A2',150,Channel('cuda'),native)
        actual,n=cm.transformed(x,cm.configuration(),seed,1,current)
        assert n==2 and torch.equal(expected,actual)
    # Execute complete trainer paths in a temporary directory with synthetic data.
    synthetic=[]
    with tempfile.TemporaryDirectory(prefix='s61-synthetic-') as tmp:
        p=Path(tmp);jobs=[]
        for dataset,length,mode in [('TMC',8192,'A2'),('ManySig',256,'W0')]:
            j=e.job('SYNTHETIC',dataset,0,2023,61061,cm.configuration(),mode=mode);j['epochs']=2
            raw={r:dict(x=torch.randn(8,2,length,device='cuda'),y=torch.arange(8,device='cuda')%(6 if dataset=='ManySig' else 10),rx=torch.zeros(8,dtype=torch.int64,device='cuda')) for r in ('train','validation')}
            write(p/'SYNTHETIC_REGISTRATION.json',dict(jobs=[j]))
            with patch.object(e,'RUNS',p/'runs'),patch.object(e,'PUB',p),patch.object(e,'EXEC',p):
                save=e.atomic_torch
                def capture(path,value):
                    save(path,value)
                    if Path(path).name=='resume.pt' and value['history'][-1]['epoch']==1:save(p/'epoch1.pt',value)
                with patch.object(e,'atomic_torch',capture):r=e.fit(j,raw)
                assert r['epochs_completed']==2 and r['updates']==2
                again=e.fit(j,raw);assert again==r
                snap=torch.load(p/'runs'/j['id']/'resume.pt',map_location='cpu',weights_only=True)
                assert snap['history'][-1]['epoch']==2 and snap['optimizer']['state']
                # Remove only this temporary synthetic completion marker, then replay epoch2.
                result_path=(p/'runs'/j['id']/'result.json').resolve();assert result_path.is_relative_to(p.resolve());result_path.unlink()
                import shutil
                shutil.copyfile(p/'epoch1.pt',p/'runs'/j['id']/'resume.pt')
                replay=e.fit(j,raw);actual=torch.load(p/'runs'/j['id']/'resume.pt',map_location='cpu',weights_only=True)
                assert all(torch.equal(v,actual['model'][k]) for k,v in snap['model'].items())
                assert replay['source_RX_equal_CE']==r['source_RX_equal_CE']
                if mode=='W0':assert all(torch.equal(v,actual['ema'][k]) for k,v in snap['ema'].items())
                synthetic.append(dict(dataset=dataset,mode=mode,full_epoch_checkpoint_and_completed_reuse=True,interrupted_epoch_replay_exact=True))
    import external_baselines as ext
    native=[]
    for method in (ext.b.MA,'Shen-CIS-CE','WaveMLP-adapted'):
        cm.setup(61061);m=ext.External(method,61061).cuda();x=torch.randn(4,2,8192,device='cuda');y=torch.arange(4,device='cuda')
        j=ext.unit(method,'TIFS22',5101);loss=ext.loss(m,j,x,y,cm.s.generator(61061),ext.b.Channel('cuda'))
        assert torch.isfinite(loss);loss.backward();assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        assert any(p.grad is not None and bool(p.grad.abs().sum()>0) for p in m.parameters())
        native.append(dict(method=method,finite_native_objective=True,nonzero_finite_gradients=True))
        del m,x,y,loss;torch.cuda.empty_cache()
    # Protected input gates must fail before any HDF5 open.
    import confirm,h5py,cohort_data
    with patch.object(confirm,'FINAL',Path('missing-final.json')),patch.object(h5py,'File',side_effect=AssertionError('IQ opened')) as opened:
        try:confirm.run()
        except (FileNotFoundError,PermissionError):pass
        else:raise AssertionError('Protected confirmation gate failed')
        opened.assert_not_called()
    for dataset in ('TMC','TIFS22','Fed_N210_to_RTL','ManyRx'):
        try:cohort_data.target(dataset,0,None)
        except PermissionError:pass
        else:raise AssertionError('Target gate failed')
    write(PUB/'ENGINEERING.json',dict(status='PASS',models=records,all11_ablations_on_all4_depths_finite_gradients=True,
        exact_A2_two_consecutive_minibatch_streams=True,synthetic_fit_paths=synthetic,native_external_adapters=native,
        protected_and_new_target_negative_checks=True,scientific_IQ_loaded=False,formal_new_fits=0,
        model_code_sha256=digest(HERE/'core_models.py'),engine_code_sha256=digest(HERE/'engine.py')))
    print('PASS: 24 waveform/control models,44 ablation gradients, exactA2 streams, temporary A2/W0 fit paths and data gates',flush=True)


if __name__=='__main__':run()
