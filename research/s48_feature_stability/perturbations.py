"""Declared signal transforms; none fits target statistics or updates a model."""
import numpy as np

def cfo(x,hz,fs=1e6):return np.asarray(x)*np.exp(2j*np.pi*hz*np.arange(np.shape(x)[-1])/fs)
def phase(x,radians):return np.asarray(x)*np.exp(1j*radians)
def iq_imbalance(x,image_ratio,image_phase=0.):
    if not 0<=image_ratio<1:raise ValueError('Use invertible widely-linear diagnostic ratios below one')
    x=np.asarray(x);return x+image_ratio*np.exp(1j*image_phase)*x.conj()

def timing_pair(x,offset):
    """Shift/pad and its same-content control, for a finite observation window."""
    x=np.asarray(x);k=abs(int(offset))
    if k>=x.shape[-1]:raise ValueError('Offset must be shorter than input')
    if k==0:return x.copy(),x.copy()
    shifted=np.zeros_like(x);control=np.zeros_like(x)
    if offset>0:shifted[...,k:]=x[...,:-k];control[...,:-k]=x[...,:-k]
    else:shifted[...,:-k]=x[...,k:];control[...,k:]=x[...,k:]
    return shifted,control

def selective_fir_pair(x,echo_ratio,delay=8,angle=0.):
    """Causal two-tap LTI response plus a matched leading-transient mask.

    A phenomenological channel/front-end response; not uniquely RX hardware.
    First `delay` samples are zeroed in both conditions because prior context
    is absent. This boundary condition must accompany any eventual result.
    """
    x=np.asarray(x)
    if delay<=0 or delay>=x.shape[-1]:raise ValueError('Invalid finite response delay')
    a=echo_ratio*np.exp(1j*angle);y=x.copy();y[...,delay:]+=a*x[...,:-delay];y/=np.sqrt(1+abs(a)**2)
    baseline=x.copy();y[...,:delay]=0;baseline[...,:delay]=0
    return y,baseline
