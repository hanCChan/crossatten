"""Bounded chirp diagnostics, not a production LoRa decoder or classifier."""
import numpy as np

def reference(length=1024,fs=1e6,bw=125000,direction=1):
    n=np.arange(length,dtype=np.float64)
    return np.exp(direction*1j*np.pi*(bw/fs)*(n*n/length-n))

def make_frame(cfo_hz=0.,timing_samples=0.,snr_db=None,fs=1e6,bw=125000,sf=7,rng=None):
    """Eight upchirps, two shifted sync chirps, 2.25 downchirps; zero tail.

    This analytic frame omits coding/header/payload and SFO/multipath. Positive
    timing delays the entire frame; no circular shift of the frame is used.
    """
    length=int(round(fs*2**sf/bw));n=np.arange(14*length,dtype=np.float64);s=n-timing_samples
    z=np.zeros(len(n),dtype=np.complex128)
    for start,stop,sign,shift in ((0,8*length,1,0),(8*length,9*length,1,length/16),
                                 (9*length,10*length,1,length/8),(10*length,12.25*length,-1,0)):
        mask=(s>=start)&(s<stop);q=(s[mask]-start+shift)%length
        z[mask]=np.exp(sign*1j*np.pi*(bw/fs)*(q*q/length-q))
    z*=np.exp(2j*np.pi*cfo_hz*n/fs)
    if snr_db is not None:
        rng=np.random.default_rng(450200) if rng is None else rng
        sigma=np.sqrt(10.**(-snr_db/10)/2)
        z+=sigma*(rng.standard_normal(len(n))+1j*rng.standard_normal(len(n)))
    return z,length

def peak_frequency(x,direction=1,fs=1e6,bw=125000,oversample=16):
    length=len(x);v=np.asarray(x)*reference(length,fs,bw,direction).conj()
    native=np.abs(np.fft.fft(v))**2
    concentration=float(native.max()/max(native.sum(),1e-30))
    nfft=length*oversample;power=np.abs(np.fft.fft(v,nfft))**2;k=int(power.argmax())
    y=np.log(np.maximum(power[[(k-1)%nfft,k,(k+1)%nfft]],1e-300));den=y[0]-2*y[1]+y[2]
    delta=float(.5*(y[0]-y[2])/den) if abs(den)>1e-14 else 0.
    position=k+np.clip(delta,-.5,.5)
    frequency=(position/nfft*fs+fs/2)%fs-fs/2
    return float(frequency),concentration

def modulo_cfo(x,length=1024,fs=1e6):
    # Ignore the first chirp to avoid frame-start zero padding.
    parts=np.asarray(x[length:8*length]).reshape(7,length)
    cross=np.sum(parts[1:]*parts[:-1].conj(),axis=1)
    phase=np.angle(np.sum(cross));period=fs/length
    angles=np.angle(cross);res=np.angle(np.exp(1j*(angles-phase)))
    coh=abs(np.vdot(parts[:-1].ravel(),parts[1:].ravel()))/np.sqrt(max(float(np.sum(abs(parts[:-1])**2)*np.sum(abs(parts[1:])**2)),1e-30))
    return float(phase*period/(2*np.pi)),float(res.std()*period/(2*np.pi)),float(coh)

def joint_estimate(x,length=1024,fs=1e6,bw=125000):
    if len(x)<13*length:raise ValueError('A complete guarded preamble/SFD context is required')
    up=[peak_frequency(x[k*length:(k+1)*length],1,fs,bw) for k in (1,2,3,4,5,6,7)]
    # Integer-chirp grid preserves the same timing reference for up/down windows.
    down={k:peak_frequency(x[k*length:(k+1)*length],-1,fs,bw) for k in range(8,13)}
    first=max(range(8,12),key=lambda k:min(down[k][1],down[k+1][1]))
    fu=float(np.median([v[0] for v in up]));fd=float(np.mean([down[first][0],down[first+1][0]]))
    lag,std,coh=modulo_cfo(x,length,fs);period=fs/length
    coarse=(fu+fd)/2;integer=int(np.rint((coarse-lag)/period));fine=lag+integer*period
    sto=(fd-fu)/(2*bw/length)
    residual=float(abs((coarse-lag+period/2)%period-period/2))
    up_min=float(min(v[1] for v in up));down_min=float(min(down[first][1],down[first+1][1]))
    physical_shape=bool(coh>=.8 and up_min>=.25 and down_min>=.25)
    return dict(lag_cfo_hz=lag,updown_cfo_hz=coarse,integer_branch=integer,joint_cfo_hz=fine,timing_samples=sto,
        modulo_consistency_hz=residual,within_packet_lag_std_hz=std,repeat_coherence=coh,
        up_tone_min=up_min,down_pair_tone_min=down_min,down_pair_first_chirp=first,
        physical_shape_gate=physical_shape,diagnostic_gate=bool(physical_shape and residual<=30),
        up_frequency_hz=fu,down_frequency_hz=fd)

def retained_energy(x,fs=1e6,halfband=62500):
    spectrum=np.fft.fft(x);energy=np.abs(spectrum)**2;keep=np.abs(np.fft.fftfreq(len(x),1/fs))<=halfband
    return float(energy[keep].sum()/max(energy.sum(),1e-30))

def compensate(x,cfo_hz,fs=1e6):return x*np.exp(-2j*np.pi*cfo_hz*np.arange(len(x))/fs)
