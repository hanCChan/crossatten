"""S59-A format, content-hash and descriptive physical audit. No model imports."""
import argparse
import csv
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
import h5py
import numpy as np


def write_csv(path, rows, fields=None):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary(a):
    a = np.asarray(a)
    finite = a[np.isfinite(a)]
    result = {'n': int(a.size), 'nonfinite': int(a.size - finite.size)}
    if finite.size:
        result.update(dict(zip(('min', 'p05', 'median', 'p95', 'max'),
                               map(float, np.percentile(finite, [0, 5, 50, 95, 100])))))
        result['mean'] = float(np.mean(finite))
    return result


def physical(a):
    """Diagnostics only. Lag/chirp slope do not certify sample rate or CFO truth."""
    x = a[:8192] + 1j * a[8192:]
    power = abs(x)**2
    result = {'rms': float(np.sqrt(power.mean())),
              'papr_db': float(10*np.log10(power.max()/power.mean())),
              'phase_first_sample_rad': float(np.angle(x[0]))}
    for lag in [256, 512, 1024, 2048]:
        u, v = x[:-lag], x[lag:]
        result[f'lag_{lag}_coherence'] = float(abs(np.vdot(u, v)) /
                                                np.sqrt(np.vdot(u, u).real*np.vdot(v, v).real))
    result['periodic_phase_rate_hz_modulo_976_5625_assuming_1MHz'] = float(
        np.angle(np.vdot(x[:-1024], x[1024:])) * 1e6 / (2*np.pi*1024))
    delta = x[1:] * x[:-1].conj()
    result['median_chirp_phase_second_difference_rad'] = float(np.median(np.angle(delta[1:] * delta[:-1].conj())))
    spectrum = abs(np.fft.fftshift(np.fft.fft(x*np.hanning(len(x)))))**2
    cumulative = np.cumsum(spectrum)/spectrum.sum()
    indexes = np.searchsorted(cumulative, [.005, .5, .995])
    result['occupied_99pct_bandwidth_cycles_per_sample'] = float((indexes[2]-indexes[0])/len(x))
    result['spectral_median_cycles_per_sample'] = float(indexes[1]/len(x)-.5)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--research-root', type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((out/'ARCHIVE_MANIFEST.json').read_text())
    assert manifest['complete'] and len(manifest['members']) == 13
    known = {Path(m['path']).resolve() for m in manifest['members']}
    files = sorted(args.root.rglob('*.h5'))
    assert {p.resolve() for p in files} == known
    packet_groups, input_groups = defaultdict(list), defaultdict(list)
    metadata, coverage, diagnostics, stats, packets = [], [], [], [], []
    for path in files:
        name = path.relative_to(args.root).as_posix()
        with h5py.File(path, 'r') as f:
            descriptor = {'file': name, 'attrs': {k: str(v) for k,v in f.attrs.items()}, 'datasets': {}}
            for key in f:
                item = f[key]
                descriptor['datasets'][key] = {'shape': list(item.shape), 'dtype': str(item.dtype),
                    'attrs': {k: str(v) for k,v in item.attrs.items()}}
            assert set(f.keys()) == {'data','label','CFO','SNR'}
            data = f['data']
            labels = f['label'][:].ravel()
            assert data.shape == (len(labels),16384) and data.dtype == np.float64
            assert np.array_equal(labels, labels.astype(int))
            cfo, snr = f['CFO'][:].ravel(), f['SNR'][:].ravel()
            assert len(cfo) == len(snr) == len(labels)
            unique = sorted(map(int, np.unique(labels)))
            selected = set()
            for label in unique:
                indexes = np.flatnonzero(labels == label)
                # Fixed first eight rows per class: inspection only, no selection by signal values.
                selected.update(map(int,indexes[:8]))
                coverage.append({'file': name,'raw_label':label,'packets':len(indexes),
                    'first_row': int(indexes[0]), 'last_row':int(indexes[-1])})
                for field, values in [('CFO_stored_units',cfo),('SNR_stored_units',snr)]:
                    stats.append({'file':name,'raw_label':label,'field':field,**summary(values[indexes])})
            finite_rows = zero_rows = 0
            for start in range(0,len(labels),64):
                block = data[start:start+64]
                for offset, row in enumerate(block):
                    index = start+offset
                    is_finite = bool(np.isfinite(row).all())
                    is_zero = bool(np.all(row == 0))
                    finite_rows += is_finite
                    zero_rows += is_zero
                    raw_hash = hashlib.sha256(np.asarray(row,dtype='<f8').tobytes()).hexdigest()
                    input_hash = hashlib.sha256(np.asarray(row,dtype='<f4').tobytes()).hexdigest()
                    identity = (name,index,int(labels[index]))
                    packet_groups[raw_hash].append(identity)
                    input_groups[input_hash].append(identity)
                    packets.append({'file':name,'hdf_row':index,'raw_label':int(labels[index]),
                        'iq_float64_sha256':raw_hash,'iq_float32_sha256':input_hash,
                        'CFO_stored':float(cfo[index]),'SNR_stored':float(snr[index])})
                    if index in selected and is_finite and not is_zero:
                        diagnostics.append({'file':name,'hdf_row':index,'raw_label':int(labels[index]),**physical(row)})
            descriptor.update(rows=len(labels),labels=unique,finite_rows=int(finite_rows),zero_rows=int(zero_rows))
            metadata.append(descriptor)
        print(f'{name}: {len(labels)} packets; {finite_rows} finite; {zero_rows} zero',flush=True)
    duplicates = []
    for representation, groups in [('float64',packet_groups),('float32',input_groups)]:
        for sha, values in groups.items():
            if len(values)>1:
                duplicates.append({'representation':representation,'sha256':sha,'n':len(values),
                    'occurrences':[{'file':f,'row':r,'raw_label':y} for f,r,y in values]})
    prior, prior_ledger_sources = defaultdict(list), []
    for path in sorted((args.research_root/'s53_shen_tifs2022/evidence').glob('*_PACKETS.csv')):
        count=0
        for row in csv.DictReader(path.open(encoding='utf-8')):
            prior[row['iq_float32_sha256']].append({'study':'S53','file':path.name,'row':row['hdf_row']})
            count+=1
        prior_ledger_sources.append({'file':str(path),'rows':count,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    # Only previously authorized, frozen original source/dev caches; no Confirm/protected IQ access.
    old_freeze=args.research_root/'s56_shen_w0/evidence/S56_DATA_FREEZE.json'
    old_protocol=json.loads((args.research_root.parent/'configs/protocol.json').read_text())
    freeze=json.loads(old_freeze.read_text())
    denied=set(old_protocol['blind_receivers_never_open']+old_protocol['confirm_receivers'])
    expected={rx for fold in old_protocol['folds'] for rx in fold['source']}
    assert len(expected)==10 and set(freeze['cells'])==expected and not expected.intersection(denied)
    for rx in sorted(expected):
        item=freeze['cells'][rx]
        folder=Path(item['path']).resolve()
        assert folder==Path('D:/crossatten/stage_1/13-mixer-cfo-mechanisms/cache/shen',rx).resolve()
        path=folder/'x.npy'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==item['files_sha256']['x.npy']
        x=np.load(path,mmap_mode='r',allow_pickle=False)
        assert x.shape==(2000,2,8192) and x.dtype==np.float32
        for index,row in enumerate(x):
            sha=hashlib.sha256(np.asarray(row,dtype='<f4').tobytes()).hexdigest()
            prior[sha].append({'study':'S56/S58 allowed TMC cache','rx':rx,'cache_position':index})
        prior_ledger_sources.append({'file':str(path),'rows':len(x),'sha256':item['files_sha256']['x.npy']})
    cross_study=[]
    for sha,values in input_groups.items():
        if sha in prior:
            cross_study.append({'iq_float32_sha256':sha,'current':values,'prior':prior[sha]})
    result={'metadata':metadata,'total_packets':len(packets),'format_all_finite':all(d['finite_rows']==d['rows'] for d in metadata),
        'zero_rows':sum(d['zero_rows'] for d in metadata),'unique_float64_packets':len(packet_groups),
        'unique_float32_packets':len(input_groups),'duplicate_groups':duplicates,
        'cross_study_duplicate_groups':cross_study,'prior_comparison_sources':prior_ledger_sources,
        'Confirm_IQ_access':False,'protected_IQ_access':False,
        'diagnostic_sampling':'first eight rows per raw label per file; fixed before observed values',
        'models_loaded':0,'training_started':False,'target_predictions_computed':False}
    (out/'AUDIT_RESULTS.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    write_csv(out/'FILE_LABEL_COVERAGE.csv',coverage)
    write_csv(out/'PACKET_HASH_LEDGER.csv',packets)
    write_csv(out/'CFO_SNR_BY_FILE_TX.csv',stats)
    write_csv(out/'PHYSICAL_DIAGNOSTICS.csv',diagnostics)
    (out/'PHYSICAL_SUMMARY.json').write_text(json.dumps({name:{field:summary([r[field] for r in diagnostics if r['file']==name])
        for field in diagnostics[0] if field not in ('file','hdf_row','raw_label')} for name in sorted({r['file'] for r in diagnostics})},indent=2))
    print(json.dumps({k:result[k] for k in ['total_packets','unique_float64_packets','unique_float32_packets','zero_rows']}))
    print('Duplicate groups',len(duplicates),'cross-study groups',len(cross_study),flush=True)


if __name__=='__main__':
    main()
