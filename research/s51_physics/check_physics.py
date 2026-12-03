"""Verify inference equivalence, augmentation replay and nonwrapping timing on synthetic IQ."""
import math
from physical import (ARMS, Channel, TAPS, FS, F, augmented_views, complex_iq, fractional,
                      generator, logits_features, rotate, torch)
from cohort import PUB
from run_experiment import build, cpu_model, setup, write_json


def check():
    setup(51)
    torch.backends.cudnn.allow_tf32=False
    model=build(ARMS[0],51).cuda().eval()
    x=torch.randn((4,2,8192),generator=generator(51001),device="cuda")
    default=model(x)
    scores,z=logits_features(model,ARMS[0],x)
    if not torch.equal(default,scores) or z.shape!=(4,64) or sum(p.numel() for p in model.parameters())!=133690:
        raise ValueError("Inference or pooling changed")
    checker=Channel("cuda")
    paired={}
    saved=[]
    for arm in ("A0","A1","A2","A3"):
        streams=[generator(701+k) for k in range(3)]
        states=[g.get_state() for g in streams]
        first=augmented_views(x,arm,150,checker,streams)
        for g,s in zip(streams,states,strict=True):
            g.set_state(s)
        replay=augmented_views(x,arm,150,checker,streams)
        if not torch.equal(first,replay) or torch.equal(*first.chunk(2)):
            raise ValueError("Physical view replay or independence failed")
        paired[arm]=True
        if arm in ("A2","A3"):
            saved.append(first)
    if not torch.equal(*saved):
        raise ValueError("A2 and A3 augmentation mismatch")
    dt=torch.arange(-TAPS,8192+TAPS,device="cuda",dtype=torch.float64)
    freq=10000
    tone=torch.polar(torch.ones_like(dt),2*math.pi*freq/FS*dt)
    raw=torch.stack((tone.real,tone.imag)).float()[None]
    inner=raw[:,:,TAPS:-TAPS]
    edge=torch.cat((raw[:,:,:TAPS],raw[:,:,-TAPS:]),dim=2)
    errors={}
    for d in (-.5,.5):
        actual=complex_iq(fractional(inner,edge,d))
        reference=tone[TAPS:-TAPS]*torch.exp(torch.tensor(-2j*math.pi*freq*d/FS,device="cuda",dtype=torch.complex128))
        errors[str(d)]=float((actual-reference).abs().max())
    if max(errors.values())>.001:
        raise ValueError("Timing sign or edge mismatch")
    rotated=complex_iq(rotate(inner,100,math.pi/2))
    expected=tone[TAPS:-TAPS]*torch.exp(1j*(2*math.pi*100/FS*(dt[TAPS:-TAPS])+math.pi/2))
    if (rotated-expected).abs().max()>.00001:
        raise ValueError("CFO/phase mismatch")
    model.train()
    logits,embedding=logits_features(model,ARMS[0],saved[0])
    a,b=embedding.chunk(2)
    pc=(1-F.cosine_similarity(a,b)).mean()
    pc.backward()
    if not any(p.grad is not None and p.grad.abs().max()>0 for p in model.net.embedder.parameters()):
        raise ValueError("Consistency gradient missing")
    write_json(PUB/"S51_PHYSICS_CHECKS.json",dict(original_logits_bit_exact=True,pooled_dimensions=64,parameters=133690,
               rng_replay_and_distinct_views=paired,identical_A2_A3_view_draws=True,consistency_gradient_to_embedder=True,
               half_sample_complex_tone_max_abs_error=errors,cfo_hz_sign_and_phase_radians_verified=True))


if __name__=="__main__":
    check()

