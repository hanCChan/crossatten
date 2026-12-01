"""Known-truth CFO/timing/SNR/format tests; retain every case, including failure."""
from pathlib import Path
import csv,hashlib,json,time
import numpy as np
from physics import make_frame,joint_estimate,retained_energy,compensate
HERE=Path(__file__).resolve().parent

def main():
    start=time.time();rows=[];rng=np.random.default_rng(450201)
    cfos=(-4000.,-1126.0625,-149.5,0.,149.5,1126.0625,4000.)
    times=(-32.,-8.,0.,8.,32.)
    snrs=(None,40,20,10,0,-10)
    for cfo in cfos:
        for sto in times:
            for snr in snrs:
                for repeat in range(3):
                    x,length=make_frame(cfo,sto,snr,rng=rng);v=joint_estimate(x,length)
                    rows.append(dict(true_cfo_hz=cfo,true_timing_samples=sto,snr_db='noiseless' if snr is None else snr,repeat=repeat,
                        cfo_error_hz=v['joint_cfo_hz']-cfo,timing_error_samples=v['timing_samples']-sto,
                        trueib_retained_energy=retained_energy(x[:8*length]),**v))
    path=HERE/'SYNTHETIC_CASES.csv'
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    groups=[]
    for snr in ('noiseless',40,20,10,0,-10):
        values=[r for r in rows if r['snr_db']==snr];accepted=[r for r in values if r['diagnostic_gate']]
        groups.append(dict(snr_db=snr,cases=len(values),accepted=len(accepted),
            all_case_cfo_mae_hz=float(np.mean([abs(r['cfo_error_hz']) for r in values])),
            all_case_timing_mae_samples=float(np.mean([abs(r['timing_error_samples']) for r in values])),
            accepted_max_cfo_error_hz=max((abs(r['cfo_error_hz']) for r in accepted),default=None),
            accepted_max_timing_error_samples=max((abs(r['timing_error_samples']) for r in accepted),default=None)))
    formats=[]
    for bw in (62500,125000,250000):
        for sf in (7,8,9):
            x,length=make_frame(0,0,None,bw=bw,sf=sf)
            # Old fixed detector settings are deliberately retained in this check.
            observed=np.pad(x,(0,max(0,14*1024-len(x))))[:14*1024]
            fixed=joint_estimate(observed,1024,1e6,125000)
            formats.append(dict(actual_bw_hz=bw,actual_sf=sf,actual_chirp_samples=length,
                fixed_detector_shape_accepts=fixed['physical_shape_gate'],fixed_detector_coherence=fixed['repeat_coherence'],
                fixed_detector_tone_min=fixed['up_tone_min'],retained_by_125k_trueib=retained_energy(x[:8*length])))
    # A controlled example of deleting TX-related frequency information, not RFFI accuracy.
    a,_=make_frame(2750);b,_=make_frame(3250);qa=compensate(a,2750);qb=compensate(b,3250)
    before=float(np.linalg.norm(a-b)/np.sqrt(len(a)));after=float(np.linalg.norm(qa-qb)/np.sqrt(len(qa)))
    assert after<1e-10 and before>.1
    stable=[r for r in rows if r['snr_db'] in ('noiseless',40,20) and r['diagnostic_gate']]
    max_cfo=max(abs(r['cfo_error_hz']) for r in stable);max_time=max(abs(r['timing_error_samples']) for r in stable)
    high=[r for r in rows if r['snr_db'] in ('noiseless',40,20)]
    high_pass=bool(len(stable)==len(high) and max_cfo<=30 and max_time<=.5)
    result=dict(stage='S45-B',client_date='2026-12-01',cases=len(rows),seed=450201,source_iq_reads=0,target_iq_reads=0,formal_fits=0,
        grid=dict(cfo_hz=cfos,timing_samples=times,snr_db=['noiseless',40,20,10,0,-10],repetitions=3),
        grid_basis='Fixed engineering stress grid covering multiple CFO aliases; not a fitted target range',
        estimator='up/down coarse CFO plus chirp-lag fractional CFO; fixed 30 Hz modulo-consistency quality check',
        summaries=groups,format_checks=formats,high_snr_gate_pass=high_pass,
        high_snr_thresholds=dict(snr_at_least_db=20,max_cfo_error_hz=30,max_timing_error_samples=.5,required_coverage=1.),
        high_snr_observed=dict(accepted=len(stable),total=len(high),max_cfo_error_hz=max_cfo,max_timing_error_samples=max_time),
        tx_frequency_removal_example=dict(tx_frequency_separation_hz=500,normalized_waveform_distance_before=before,after_oracle_total_cfo_compensation=after,
            interpretation='Oracle total-CFO removal deletes this synthetic TX-associated cue; no neural model or accuracy result'),
        physical_default='No CFO compensation is added to classification',
        unsupported=['Unknown SFD format, SFO, multipath, impulsive noise, clipping, collisions, packet decoding/CRC, real CFO ground truth'],
        code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')},elapsed_seconds=round(time.time()-start,3))
    (HERE/'S45B_SYNTHETIC_GATE.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(f'S45-B: {len(rows)} synthetic cases retained; high-SNR gate={high_pass}; CFO max={max_cfo:.4f} Hz; timing max={max_time:.4f} samples',flush=True)

if __name__=='__main__':main()
