"""RX1 source-time diagnostics. No RX2 waveform or target/model access."""
from pathlib import Path
import argparse,csv,hashlib,json,time
import numpy as np
from physics import joint_estimate,retained_energy

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')

class SourceAccess:
    def __init__(self,run_id):
        self.policy=json.loads((HERE/'access_policy.json').read_text(encoding='utf-8'));self.reads=0;self.samples=0
        self.log=HERE/(run_id+'_ACCESS.jsonl')
        if self.log.exists():raise FileExistsError('Preserve the prior log; use a distinct explicit run id for a new audit')
        self.root=Path(self.policy['raw_root']).resolve();self.run_id=run_id
    def require(self,rx,tx,start,end):
        p=self.policy
        if rx not in p['waveform_receiver_allowlist'] or tx not in p['transmitters']:
            raise PermissionError('Receiver/TX not allowed; file remains closed')
        lo,hi=[int(v*p['sample_rate_hz']) for v in p['allowed_source_seconds']]
        if not (lo<=start<end<=hi):raise PermissionError('Whole guarded context must fit source training interval')
        if self.reads>=p['max_waveform_reads']:raise PermissionError('Source-audit read budget exhausted')
    def read(self,rx,tx,start,end):
        self.require(rx,tx,start,end);path=(self.root/rx/f'Device{tx}_IQ.dat').resolve()
        assert path.is_relative_to(self.root) and path.stat().st_size==160000000
        stat=path.stat();begin=time.perf_counter()
        with path.open('rb') as f:f.seek(start*8);payload=f.read((end-start)*8)
        assert len(payload)==(end-start)*8 and path.stat().st_mtime_ns==stat.st_mtime_ns
        result=np.frombuffer(payload,dtype='<c8').astype(np.complex128);assert np.isfinite(result).all()
        self.reads+=1;self.samples+=len(result)
        entry=dict(client_date='2026-12-01',run_id=self.run_id,rx=rx,tx=tx,start_sample=start,end_sample_exclusive=end,
            complex_samples=len(result),bytes_read=len(payload),role='source_train_physics',source_window_sha256=hashlib.sha256(payload).hexdigest(),
            access_policy_sha256=sha(HERE/'access_policy.json'),elapsed_seconds=time.perf_counter()-begin)
        with self.log.open('a',encoding='utf-8',newline='\n') as f:f.write(json.dumps(entry,ensure_ascii=False)+'\n')
        return result

def permission_test():
    # Calls require() only: no opener, no metadata or scientific file reads.
    access=SourceAccess.__new__(SourceAccess);access.policy=json.loads((HERE/'access_policy.json').read_text());access.reads=0
    rejected=0
    for rx,start,end in [('RX2',1,100),('RX1',-1,100),('RX1',15000000,15001024),('RX1',9999990,10000001)]:
        try:access.require(rx,1,start,end)
        except PermissionError:rejected+=1
        else:raise AssertionError((rx,start,end))
    assert rejected==4
    return dict(denials_before_open=4,hdf_files_opened=0,real_files_opened_in_permission_test=0)

def event_and_split_audit(records):
    by={(r['rx'],r['tx']):r for r in records};events=[];split_rows=[]
    for tx in range(1,26):
        arrays=[]
        for rx in ('RX1','RX2'):
            starts=np.array([r['start'] for r in by[rx,tx]['records']],dtype=np.int64)
            source=starts[(starts>=0)&(starts+8192<=10000000)];arrays.append(source)
            counts={}
            for name,lo,hi in (('train',0,10000000),('validation',10500000,14000000),('target',15000000,20000000)):
                chosen=starts[(starts>=lo)&(starts+8192<=hi)];counts[name]=len(chosen)
                assert len(chosen)==by[rx,tx]['counts'][{'train':'train','validation':'val','target':'target'}[name]]
            split_rows.append(dict(rx=rx,tx=tx,**counts,within_record_guard_samples=500000,full_crop_fits=True))
        v1,v2=arrays;hypotheses=[]
        for shift in (-2,-1,0,1,2):
            left=v1[max(0,-shift):];right=v2[max(0,shift):];n=min(len(left),len(right))
            d=right[:n]-left[:n];center=float(np.median(d))
            hypotheses.append(dict(index_shift=shift,pairs=n,offset_samples=center,residual_mad_samples=float(np.median(abs(d-center))),
                                   max_residual_samples=float(np.max(abs(d-center)))))
        events.append(dict(tx=tx,ordinal_hypotheses=hypotheses,
            source_interpacket_median_samples=float(np.median(np.diff(v1))),
            absolute_event_identity_verified=False,note='Small ordinal timing residuals are compatible with shared events but periodic sequences leave whole-packet ambiguity'))
    return dict(source_timestamp_diagnostics=events,split_checks=split_rows,target_waveform_reads=0,
                metadata_source='Previously frozen S07 detection starts only',
                conclusion='Within-file temporal guards pass. Cross-RX absolute event separation is not established by dates/periodic preambles alone.')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-id',default='s45b_source_v1');args=parser.parse_args()
    if not args.run_id.replace('_','').isalnum():raise ValueError('Use a simple run identifier')
    access=SourceAccess(args.run_id);records=json.loads((ROOT/'07-wifi-osu/osu_data_manifest.json').read_text())['records']
    rows=[];length=1024;guard=128
    for tx in range(1,26):
        r=next(r for r in records if r['rx']=='RX1' and r['tx']==tx)
        meta=access.root/'RX1'/f'Device{tx}_IQ.sigmf-meta'
        assert sha(meta)==r['metadata_sha256']
        meta_json=json.loads(meta.read_text(encoding='utf-8'))['_metadata'];assert meta_json['global']['core:datatype']=='cf32'
        starts=[v['start'] for v in r['records'] if v['start']-guard>=0 and v['start']+14*length+guard<=10000000][:3]
        assert len(starts)==3
        for start in starts:
            context=access.read('RX1',tx,start-guard,start+14*length+guard)
            x=context[guard:-guard];v=joint_estimate(x)
            phase=np.angle(context[1:]*context[:-1].conj())/(2*np.pi)
            smooth=np.convolve(phase,np.ones(17)/17,mode='same');drops=smooth[:-17]-smooth[17:]
            positions=np.arange(len(drops))+9-guard;mask=(positions>=-64)&(positions<=64)
            reset=int(positions[mask][np.argmax(drops[mask])])
            before=retained_energy(x[:8192])
            rows.append(dict(tx=tx,rx='RX1',archived_start_sample=start,guard_samples=guard,context_samples=len(context),
                chirp_reset_offset_samples=reset,max_local_reset_drop_cycles=float(drops[mask].max()),
                trueib_retained_energy=before,**v,
                real_cfo_ground_truth_available=False,correction_applied_to_classifier=False))
        if tx%5==0:print(f'S45-B source physical QC {tx}/25 TX; {access.reads}/75 guarded windows',flush=True)
    with (HERE/'SOURCE_PHYSICS_QC.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    events=event_and_split_audit(records);js(HERE/'EVENT_SPLIT_AUDIT.json',events)
    accepted=[r for r in rows if r['diagnostic_gate']]
    summary=dict(stage='S45-B',client_date='2026-12-01',run_id=args.run_id,source_windows=len(rows),complex_samples_decoded=access.samples,
        source_bytes_read=8*access.samples,receiver='RX1',time_block_seconds=[0,10],target_iq_reads=0,rx2_iq_reads=0,hdf_opens=0,
        scientific_classifier_inference=0,formal_fits=0,permission_test=permission_test(),physical_shape_pass=sum(r['physical_shape_gate'] for r in rows),
        diagnostic_consistency_pass=len(accepted),real_cfo_ground_truth=False,
        joint_cfo_range_hz=[min(r['joint_cfo_hz'] for r in rows),max(r['joint_cfo_hz'] for r in rows)],
        timing_estimate_range_samples=[min(r['timing_samples'] for r in rows),max(r['timing_samples'] for r in rows)],
        modulo_consistency_hz=dict(median=float(np.median([r['modulo_consistency_hz'] for r in rows])),maximum=max(r['modulo_consistency_hz'] for r in rows)),
        trueib_energy_fraction=dict(minimum=min(r['trueib_retained_energy'] for r in rows),median=float(np.median([r['trueib_retained_energy'] for r in rows])),maximum=max(r['trueib_retained_energy'] for r in rows)),
        adopted_preprocessing_change='NONE',classifier_cfo_compensation='NONE',event_identity_gate=False,
        s47_recommendation='MODIFY_PROTOCOL_BEFORE_FREEZE_NOT_A_NEW_TRAINING_AUTHORIZATION',
        unresolved=['Source CFO/STO consistency is not calibrated real-data ground truth or a full validated decoder.',
            'Target-free event IDs/hardware timestamps needed to bound whole-packet clock ambiguity.',
            'RX2 source-time physical audit and finalized common-band baseline policy not completed this round.'],
        access_log_sha256=sha(access.log),code_sha256={p.name:sha(p) for p in HERE.glob('*.py')},access_policy_sha256=sha(HERE/'access_policy.json'))
    js(HERE/'S45B_SOURCE_GATE.json',summary)
    print(f"Source audit: {len(accepted)}/{len(rows)} diagnostic checks pass; no classifier or target reads; adopted changes NONE",flush=True)

if __name__=='__main__':main()
