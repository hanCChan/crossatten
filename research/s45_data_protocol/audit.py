"""Read-only S45 provenance audit; no training or model inference.

Hashes 50 historical IQ records. Decodes only three historical source-train
windows per RX1 transmitter for descriptive physical QC. RX2 IQ is never decoded.
"""
from pathlib import Path
import argparse,collections,csv,hashlib,json,statistics,subprocess
import h5py,numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
PAPER=ROOT/'publication/tifs_hstem'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def csvwrite(p,rows):
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def metadata(p):
    j=json.loads(p.read_text(encoding='utf-8'));m=j.get('_metadata',j)
    g=m.get('global',{});c=m.get('captures',[{}])[0];a=m.get('annotations',[{}])[0]
    tx=a.get('wines:transmitter',{});identity=tx.get('ID',{})
    return dict(datatype=g.get('core:datatype'),sample_rate=g.get('core:sample_rate'),date=c.get('core:date'),
                sample_count=a.get('core:sample_count'),frequency=c.get('frequency',c.get('core:frequency')),
                tx_id=identity.get('Transmitter ID',tx.get('device_id')),transmission_id=identity.get('Transmission ID'),
                tx_model=tx.get('model'),description=g.get('core:description',''))

def main():
    p=argparse.ArgumentParser();p.add_argument('--osu-root',type=Path,required=True);a=p.parse_args()
    raw=a.osu_root.resolve();assert raw.is_dir()
    frozen={str(f.relative_to(PAPER)).replace('\\','/'):sha(f) for f in (PAPER/'figure_data').rglob('*') if f.is_file()}
    ev=json.loads((PAPER/'EVIDENCE_SOURCES.json').read_text(encoding='utf-8'));pins={}
    for key,r in ev.items():
        if not isinstance(r,dict) or not all(x in r for x in ('commit','path','sha256')):continue
        b=subprocess.check_output(['git','show',f"{r['commit']}:{r['path']}"],cwd=ROOT)
        h=hashlib.sha256(b).hexdigest();assert h==r['sha256'],key
        pins[key]=dict(**r,verified=True)
    write(HERE/'FROZEN_EVIDENCE_BASELINE.json',dict(baseline_commit='6b91fac019a27a5654ace9fddac9eebd9a033d59',figure_data=frozen,evidence_pins=pins))
    old=json.loads((ROOT/'07-wifi-osu/osu_data_manifest.json').read_text())['records']
    inv={(x['rx'],x['tx']):x for x in json.loads((ROOT/'07-wifi-osu/osu_inventory.json').read_text())}
    rows=[];source_qc=[];decoded=0
    for i,r in enumerate(old):
        meta=raw/inv[r['rx'],r['tx']]['relative'];data=meta.with_suffix('.dat');m=metadata(meta)
        row=dict(rx=r['rx'],tx=r['tx'],relative_path=str(data.relative_to(raw)).replace('\\','/'),bytes=data.stat().st_size,
                 sha256=sha(data),expected_sha256=r['raw_sha256'],metadata_sha256=sha(meta),expected_metadata_sha256=r['metadata_sha256'],**m)
        row['raw_match']=row['sha256']==r['raw_sha256'];row['metadata_match']=row['metadata_sha256']==r['metadata_sha256']
        assert row['raw_match'] and row['metadata_match'] and row['bytes']==160000000
        assert str(m['tx_id'])==str(r['tx']) and m['datatype']=='cf32' and m['sample_rate']=='1 MS/s'
        rows.append(row)
        if r['rx']=='RX1':
            starts=[v['start'] for v in r['records'] if v['start']>=0 and v['start']+12288<=10000000][:3]
            for start in starts:
                with data.open('rb') as f:f.seek(8*start);x=np.frombuffer(f.read(8*12288),dtype='<c8').astype(np.complex128)
                decoded+=len(x);w=x[:8192];v=w.reshape(8,1024);cross=np.sum(v[1:]*v[:-1].conj(),axis=1)
                lag=np.angle(cross)*1e6/(2*np.pi*1024)
                circ=np.angle(np.exp(1j*np.angle(cross)).mean());res=np.angle(np.exp(1j*(np.angle(cross)-circ)))*1e6/(2*np.pi*1024)
                n=np.arange(1024);ref=np.exp(1j*np.pi*.125*(n*n/1024-n));spec=np.abs(np.fft.fft(v*ref.conj(),axis=1))**2
                tones=spec.max(1)/spec.sum(1);coh=abs(np.vdot(w[:-1024],w[1024:]))/np.sqrt(np.vdot(w[:-1024],w[:-1024]).real*np.vdot(w[1024:],w[1024:]).real)
                source_qc.append(dict(rx='RX1',tx=r['tx'],source_start=int(start),samples=len(x),finite=bool(np.isfinite(x).all()),
                    coherence_1024=float(coh),upchirp_125k_1024_tone_median=float(np.median(tones)),upchirp_tone_min=float(tones.min()),
                    aliased_cfo_hz=float(circ*1e6/(2*np.pi*1024)),within_packet_circular_cfo_std_hz=float(res.std()),
                    rms=float(np.sqrt(np.mean(np.abs(w)**2))),max_component=float(max(abs(w.real).max(),abs(w.imag).max())),
                    duplicate_component_max_fraction=float(max(np.mean(w.real==w.real.max()),np.mean(w.imag==w.imag.max())))))
        if (i+1)%10==0:print(f'Hashed {i+1}/50 historical OSU records',flush=True)
    csvwrite(HERE/'OSU_CURRENT_INTEGRITY.csv',rows);csvwrite(HERE/'OSU_RX1_SOURCE_PHYSICS_QC.csv',source_qc)
    allmeta=[];setup=[]
    for d in sorted(raw.iterdir()):
        if not d.is_dir():continue
        ds=list(d.rglob('*.dat'));ms=list(d.rglob('*.sigmf-meta'))
        missing=[str(x.relative_to(raw)).replace('\\','/') for x in ds if not x.with_suffix('.sigmf-meta').exists()]
        setup.append(dict(setup=d.name,raw_files=len(ds),metadata_files=len(ms),bytes=sum(x.stat().st_size for x in ds),
                          missing_metadata=len(missing),missing_metadata_paths=missing,
                          subgroups=[dict(name=s.name,raw_files=len(list(s.rglob('*.dat'))),metadata_files=len(list(s.rglob('*.sigmf-meta')))) for s in d.iterdir() if s.is_dir()]))
        for f in ms:allmeta.append(dict(relative_path=f.relative_to(raw).as_posix(),sha256=sha(f),**metadata(f)))
    write(HERE/'OSU_ADDITIONAL_RECORDS.json',dict(root=str(raw),setups=setup,metadata_records=allmeta,
         caveat='Presence is not proof of new RX hardware, unused evaluation history, matching waveform configuration, or complete download. No extra-setup IQ decoded.'))
    count=list(csv.DictReader((ROOT/'07-wifi-osu/osu_detection_counts.csv').open()));counts={}
    for rx in ('RX1','RX2'):
        c=[r for r in count if r['rx']==rx];counts[rx]={}
        for part in ('train','val','target'):
            values=[int(r[part]) for r in c];counts[rx][part]=dict(total=sum(values),minimum=min(values),median=statistics.median(values),maximum=max(values),max_min_ratio=max(values)/min(values))
    hdf=[]
    protected=json.loads((ROOT/'configs/protocol.json').read_text(encoding='utf-8'))['blind_receivers_never_open']
    for group in ('raw','receiver_drift'):
        for f in sorted((Path('D:/crossatten/stage_1/data')/group).rglob('*.h5')):
            if any(rx in f.name.lower() for rx in protected):
                hdf.append(dict(group=group,path=str(f),bytes=f.stat().st_size,access='SKIPPED_PROTECTED_RECEIVER',
                                iq_decoded=False,physical_tx_identity_verified=False,history='Excluded by configs/protocol.json; no HDF open in corrected audit'))
                continue
            with h5py.File(f,'r') as h:
                label=np.asarray(h['label'][()]).ravel();values,n=np.unique(label,return_counts=True)
                datasets={};h.visititems(lambda k,v:datasets.update({k:dict(shape=list(v.shape),dtype=str(v.dtype))}) if isinstance(v,h5py.Dataset) else None)
                hdf.append(dict(group=group,path=str(f),bytes=f.stat().st_size,datasets=datasets,labels=values.tolist(),counts=n.tolist(),
                                file_attributes={k:str(v) for k,v in h.attrs.items()},iq_decoded=False,
                                physical_tx_identity_verified=False,history=('receiver_drift test cells exposed by S44' if group=='receiver_drift' else ('Location metadata only; exposure and excluded-cohort mapping unverified' if f.name.startswith('Location') else 'Public multi-RX corpus; main-protocol exposure depends on receiver ledger'))))
    write(HERE/'SHEN_HDF_METADATA.json',hdf)
    search=Path('D:/crossatten/outputs/s45_drive_search.json');s=json.loads(search.read_text(encoding='utf-8'))
    sanitized=dict(root=s['root'],files=s['files'],directories=s['directories'],elapsed_seconds=s['elapsed_seconds'],
         access_errors_count=len(s['errors']),skipped_reparse_points=len(s['skipped_reparse_points']),raw_root=str(raw),
         archive=dict(path='D:/llm4RF/raw_osu_lora_20260706.tar.gz',bytes=Path('D:/llm4RF/raw_osu_lora_20260706.tar.gz').stat().st_size),
         private_full_search_report_sha256=sha(search),scope=s['scope'])
    write(HERE/'DRIVE_SEARCH_SUMMARY.json',sanitized)
    record=dict(stage='S45',status='RAW_INTEGRITY_PASS_PHYSICAL_PROTOCOL_NOT_FROZEN',raw_root=str(raw),
        historical_raw_records_verified=len(rows),raw_integrity_bytes=sum(r['bytes'] for r in rows),metadata_records_verified=len(rows),
        historical_raw_all_match=True,historical_metadata_all_match=True,counts=counts,
        all_osu_raw_records=sum(x['raw_files'] for x in setup),all_osu_raw_bytes=sum(x['bytes'] for x in setup),
        shen_hdf_records=len(hdf),shen_hdf_opened=sum(x.get('access')!='SKIPPED_PROTECTED_RECEIVER' for x in hdf),
        shen_hdf_protected_skipped=sum(x.get('access')=='SKIPPED_PROTECTED_RECEIVER' for x in hdf),
        source_iq_windows_decoded=len(source_qc),source_complex_samples_decoded=decoded,
        target_iq_samples_decoded=0,extra_setup_iq_samples_decoded=0,scientific_model_inference=0,formal_fits=0,
        source_qc=dict(scope='RX1 first three archived detections per TX, 0-10 s; descriptive, detector-conditioned',
            minimum_coherence=min(x['coherence_1024'] for x in source_qc),minimum_tone=min(x['upchirp_tone_min'] for x in source_qc),
            maximum_within_packet_cfo_std_hz=max(x['within_packet_circular_cfo_std_hz'] for x in source_qc)),
        cfo_alias_period_hz=976.5625,cfo_compensation_validated=False,s47_training_gate_pass=False,
        unresolved=['Setup7 BW/SF not explicitly declared in metadata; source QC is detector-conditioned, not independent ground truth.',
            'Packet identity/time alignment across RXs not proven; no independently synchronized hardware timestamps.',
            'CFO alias resolution and timing coupling not validated; no target-driven correction fitting permitted.',
            'TrueIB bandwidth and possible removal of TX-associated frequency cues require source-only validation.',
            'Additional captures require history/identity review; location/distance metadata incomplete; one day record missing.',
            'Formal physical quality thresholds, extraction, fixed seeds, update budget and author-confirmed registration pending.'])
    if (HERE/'METADATA_ACCESS_NOTE.zh-CN.md').exists():
        record['protected_metadata_access_note']='METADATA_ACCESS_NOTE.zh-CN.md'
        record['prior_audit_protected_metadata_access_count']=18
        record['prior_audit_protected_waveform_reads']=0
    write(HERE/'S45_AUDIT.json',record)
    assert all(sha(PAPER/n)==h for n,h in frozen.items())
    print(f"S45 integrity: 50/50 exact matches; {record['all_osu_raw_records']} OSU records locally; source QC {len(source_qc)} windows; formal fits 0",flush=True)

if __name__=='__main__':main()
