"""Paper/operator checks and author WaveMLP weights on permitted source RX only."""
from audit_common import *
import numpy as np
import torch
from torch.nn import functional as F
from wifi_models import ask_module,wave_module,build,logits,ASK,WAVE
from train import setup,statistics


def complex_reference(x,weight,stride,padding,transpose=False):
    batch,cin,length=x.shape
    if transpose:
        _,cout,kernel=weight.shape
        result=np.zeros((batch,cout,(length-1)*stride-2*padding+kernel),dtype=np.complex128)
        for t in range(length):
            for k in range(kernel):
                out=t*stride-padding+k
                if 0<=out<result.shape[-1]:
                    result[:,:,out]+=x[:,:,t]@weight[:,:,k]
    else:
        cout,_,kernel=weight.shape
        result=np.zeros((batch,cout,(length+2*padding-kernel)//stride+1),dtype=np.complex128)
        for t in range(result.shape[-1]):
            for k in range(kernel):
                pos=t*stride-padding+k
                if 0<=pos<length:
                    result[:,:,t]+=x[:,:,pos]@weight[:,:,k].T
    return result


def main():
    setup(65072)
    ask=ask_module()
    model=ask.PatchNet(num_classes=6).eval()
    assert model.cutoff.masks.sum(1).tolist()==[2*k-1 for k in model.cutoff.candidates]
    with torch.no_grad():
        model.koopman.theta.copy_(torch.linspace(-.5,.7,127))
    rng=np.random.default_rng(65072)
    raw=rng.normal(size=(4,2,256)).astype(np.float32)
    x=torch.from_numpy(raw)
    z=raw[:,0].astype(np.float64)+1j*raw[:,1].astype(np.float64)
    spectrum=np.fft.fftshift(np.fft.fft(z,axis=-1),axes=-1)
    mask=model.cutoff.masks[0].numpy()
    low=(spectrum*mask)[:,65:192]
    q,_=np.linalg.qr(model.koopman.U.detach().numpy().astype(np.complex128))
    operator=(q*np.exp(1j*model.koopman.theta.detach().numpy().astype(np.float64)))@q.conj().T
    evolved=low@operator.T
    embedded=np.zeros_like(spectrum)
    embedded[:,65:192]=evolved
    expected=np.fft.ifft(np.fft.ifftshift(embedded,axes=-1),axis=-1)
    expected/=np.sqrt(np.sum(np.abs(expected)**2,axis=-1,keepdims=True))+1e-8
    observed={}
    handle=model.patch_embed.register_forward_pre_hook(lambda layer,args:observed.update(iq=args[0].detach().numpy().copy()))
    with torch.no_grad():
        model(x)
    handle.remove()
    actual=observed['iq'][:,0]+1j*observed['iq'][:,1]
    error=float(np.max(np.abs(actual-expected)))
    unitary_error=float(np.max(np.abs(operator.conj().T@operator-np.eye(127))))
    assert error<2e-5 and unitary_error<1e-10
    model=model.cuda().train()
    loss=F.cross_entropy(model(x.cuda()),torch.arange(4,device='cuda')%6)
    loss.backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    assert model.cutoff.selection_logits.grad.abs().sum()>0 and model.koopman.theta.grad.abs().sum()>0
    wave=wave_module()
    import importlib
    complex_module=importlib.import_module(wave.__package__+'.ComplexOperator')
    errors={}
    for transpose in (False,True):
        module=(complex_module.ComplexConvTranspose1d if transpose else complex_module.ComplexConv1d)(2,3,4,stride=2,padding=1).double()
        values=rng.normal(size=(2,2,13))+1j*rng.normal(size=(2,2,13))
        real=module.deconv_r if transpose else module.conv_r
        imag=module.deconv_i if transpose else module.conv_i
        weight=real.weight.detach().numpy()+1j*imag.weight.detach().numpy()
        expected=complex_reference(values,weight,2,1,transpose)
        with torch.no_grad():
            actual=module(torch.from_numpy(values)).numpy()
        errors['complex_transpose' if transpose else 'complex_analysis']=float(np.max(np.abs(actual-expected)))
        assert errors['complex_transpose' if transpose else 'complex_analysis']<1e-12
    params={}
    for dataset in ('ManyRx','ManySig'):
        job=dict(dataset=dataset,method='WaveMLP-PaperNative')
        model=build(job).cuda().train()
        output=logits(model,job,torch.randn(4,2,256,device='cuda'))
        F.cross_entropy(output,torch.arange(4,device='cuda')%(10 if dataset=='ManyRx' else 6)).backward()
        assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
        params[dataset]=sum(parameter.numel() for parameter in model.parameters())
        del model
    checks=dict(status='PASS_OFFICIAL_CORES_AND_PAPER_OPERATOR_CHECKS',time=now(),ASKNet_paper_path='D:/crossatten/ASKNet.pdf',ASKNet_paper_sha256=digest('D:/crossatten/ASKNet.pdf'),WaveMLP_paper_path='D:/crossatten/WaveMLP.pdf',WaveMLP_paper_sha256=digest('D:/crossatten/WaveMLP.pdf'),paper_pages_read={'ASKNet':[1,2,3,4,5],'WaveMLP':[1,2,3,4,5]},ASK_NumPy_spectral_refinement_max_error=error,ASK_unitarity_error=unitary_error,ASK_LSG_and_SKO_gradients_verified=True,ASK_paper_code_difference='Paper Eq6-7 describe a soft Gumbel mask; official training uses hard=True straight-through. Preserve official implementation, disclose this forward-pass difference. WiSig tau=1 fixed; do not apply LoRa annealing to WiSig.',ASK_LoRa_published_candidates=list(range(256,2049,256)),ASK_LoRa_default_difference='Published Fig5 uses8candidates256..2048, unlike released default6candidates128..4096; historical default-based LoRa fits are not an exact published-configuration reproduction.',Wave_equation7_complex_convolution_errors=errors,Wave_native_J_K={'ManySig':[4,16],'ManyRx':[5,32]},Wave_actual_parameters=params,Wave_paper_parameter_count_note='ManyRx actual85258 with10 classes; paper8.45e4 matches84742 with6classes. Use actual forward metadata; do not copy the paper scalar.',Wave_historical_ManySig_difference='S61 historical selected alternate isJ5/K32, while supplied paper and released author checkpoint specifyJ4/K16. Preserve old results as a distinct variant.',Wave_missing_F_import='Inject functional symbol only for upstream length-padding branch; no source-file edits, no effect on native even256 length.',all_core_gradients_finite=True,scientific_target_IQ_loaded=False,code_sha256={str(path):digest(path) for path in (HERE/'wifi_models.py',Path(__file__),ASK/'WiSig/backbones/PatchNet.py',ASK/'WiSig/main.py',WAVE/'backbones/MyModel.py',WAVE/'backbones/WaveletOperator.py',WAVE/'backbones/ComplexOperator.py',WAVE/'main.py')})
    write(EVIDENCE/'WIFI_OFFICIAL_IMPLEMENTATION_CHECK.json',checks)
    print('PASS operator checks;',params,flush=True)
    # Native author checkpoints are validated solely on historical source RX;
    # these weights never initialize the new benchmark source fits.
    from data import prepare_source
    freeze=read(ROOT/'research/s55_wisig_hstem/evidence/S55_DATA_FREEZE.json')
    rows=[]
    for dataset in ('ManyRx','ManySig'):
        job=dict(dataset=dataset,method='WaveMLP-PaperNative',fold=0,seed=2023)
        raw,_=prepare_source(job)
        # Cache RX IDs are canonical frozen IDs; a representative source domain
        # is chosen by its first cache appearance, never by its accuracy.
        rx_id=int(raw['validation']['rx'][0])
        use=np.flatnonzero(raw['validation']['rx']==rx_id)[:1024]
        model=build(job).cuda().eval()
        weight=next((WAVE/'weights').glob(dataset+'*round0*pth'))
        state=torch.load(weight,map_location='cpu',weights_only=True)
        model.load_state_dict(state,strict=True)
        with torch.inference_mode():
            values=torch.from_numpy(raw['validation']['x'][use]).cuda()
            prediction=torch.cat([logits(model,job,block) for block in values.split(128)]).argmax(1).cpu().numpy()
        rows.append(dict(dataset=dataset,method='WaveMLP-author-native-checkpoint',fold=0,seed=2023,source_rx_id=rx_id,packets=len(use),author_checkpoint=str(weight),author_checkpoint_sha256=digest(weight),source_only=True,**statistics(raw['validation']['y'][use],prediction,10 if dataset=='ManyRx' else 6)))
        del model,raw
        torch.cuda.empty_cache()
    write_csv(RESULTS/'WAVEMLP_AUTHOR_SOURCE_VALIDATION.csv',rows)
    print('Author WaveMLP source-only validation:',[(row['dataset'],row['accuracy_pct']) for row in rows],flush=True)


if __name__=='__main__':
    main()
