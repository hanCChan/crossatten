"""Technical LoRa phase/RMS checks; these do not measure RFFI robustness."""
from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent
def estimate_modulo_cfo(x,fs=1e6,length=1024):
    count=len(x)//length
    parts=x[:count*length].reshape(count,length)
    correlations=np.sum(parts[1:]*parts[:-1].conj(),axis=1)
    return np.angle(correlations)*fs/(2*np.pi*length)

def main():
    fs=1000000;bandwidth=125000;length=1024;n=np.arange(8*length)
    t=(n%length)/fs;duration=length/fs
    chirp=np.exp(2j*np.pi*(-bandwidth*t/2+bandwidth*t*t/(2*duration)))
    period=fs/length;checks=[]
    for cfo in (0.,100.,-100.,149.5,149.5+period):
        signal=chirp*np.exp(2j*np.pi*cfo*n/fs)
        estimates=estimate_modulo_cfo(signal)
        expected=(cfo+period/2)%period-period/2
        assert np.max(np.abs(estimates-expected))<1e-8
        checks.append(dict(true_cfo_hz=cfo,expected_modulo_hz=expected,estimated_mean_hz=float(estimates.mean()),within_packet_std_hz=float(estimates.std())))
    assert abs(checks[-1]['estimated_mean_hz']-checks[-2]['estimated_mean_hz'])<1e-8
    normalize=lambda x:x/np.sqrt(np.mean(np.abs(x)**2)+1e-6)
    differences={str(gain):float(np.max(np.abs(normalize(gain*chirp)-normalize(chirp)))) for gain in (.1,1.,10.)}
    assert differences['1.0']==0 and differences['0.1']<5e-5
    result=dict(status='SYNTHETIC_PROPERTIES_VERIFIED_NOT_A_VALIDATED_OSU_CORRECTOR',fs_hz=fs,chirp_length=length,
        cfo_alias_period_hz=period,unambiguous_principal_interval_hz=[-period/2,period/2],
        checks=checks,rms_epsilon=1e-6,rms_positive_gain_max_differences=differences,
        caveats=['149.5 Hz and 1126.0625 Hz have the same chirp-lag phase; aliased phase does not uniquely determine CFO.',
                 'Ideal repeated chirps do not establish robustness to timing errors, fading, clipping, noise, or unknown SF/BW.',
                 'Positive scalar gain followed by RMS is approximately invariant above epsilon; this is a mathematical check, not a new robustness experiment.',
                 'Compensation can remove transmitter-associated frequency information as well as receiver effects; source-side protocol validation is still required.'],
        real_iq_decodes=0,real_packet_classification=0,formal_fits=0)
    (HERE/'SYNTHETIC_PHYSICS_GATE.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('Synthetic physics: CFO alias period 976.5625 Hz verified; no real packets read; OSU corrector remains unvalidated.')

if __name__=='__main__':main()
