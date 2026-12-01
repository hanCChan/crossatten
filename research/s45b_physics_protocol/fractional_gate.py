"""Additional fractional-timing coverage; no modification of the original 630 cases."""
from pathlib import Path
import hashlib,json
from physics import make_frame,joint_estimate
HERE=Path(__file__).resolve().parent
def main():
    rows=[]
    for cfo in (-4000.,-1126.0625,149.5,1126.0625,4000.):
        for timing in (-31.5,-7.25,-.5,.5,8.75,31.5):
            x,length=make_frame(cfo,timing);v=joint_estimate(x,length)
            rows.append(dict(true_cfo_hz=cfo,true_timing_samples=timing,cfo_error_hz=v['joint_cfo_hz']-cfo,
                timing_error_samples=v['timing_samples']-timing,diagnostic_gate=v['diagnostic_gate']))
    maximum_cfo=max(abs(r['cfo_error_hz']) for r in rows);maximum_timing=max(abs(r['timing_error_samples']) for r in rows)
    passed=all(r['diagnostic_gate'] for r in rows) and maximum_cfo<30 and maximum_timing<.5
    result=dict(stage='S45-B',client_date='2026-12-01',status='PASS' if passed else 'FAIL',noiseless_fractional_cases=rows,
        maximum_cfo_error_hz=maximum_cfo,maximum_timing_error_samples=maximum_timing,
        scientific_waveform_reads=0,formal_fits=0,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (HERE/'FRACTIONAL_TIMING_GATE.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(f'Fractional timing: {len(rows)} cases; pass={passed}; max CFO error {maximum_cfo:.4f} Hz; STO {maximum_timing:.4f} samples',flush=True)

if __name__=='__main__':main()
