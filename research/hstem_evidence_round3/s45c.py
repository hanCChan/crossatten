"""OSU RX2 source-only physics and candidate packet ledger."""
import json
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
from common import HERE, ROOT, csv_write, read, sha, write

sys.path.insert(0, str(ROOT / 'research/s45b_physics_protocol'))
from physics import joint_estimate, retained_energy
from source_audit import SourceAccess, event_and_split_audit

OLD = ROOT / 'research/s45b_physics_protocol'


class Rx2SourceAccess(SourceAccess):
    def __init__(self):
        self.policy = read(OLD / 'access_policy.json')
        self.policy.update(waveform_receiver_allowlist=['RX2'], rx2_waveform_reads_permitted=True,
                           purpose='RX2 source-direction physical audit. Only guarded contexts fitting 0–10s.')
        self.root = Path(self.policy['raw_root']).resolve()
        self.run_id = 's45c_rx2_source_v1'
        self.reads = self.samples = 0
        self.log = HERE / 'S45C_ACCESS.jsonl'
        if self.log.exists():
            raise FileExistsError(self.log)
        self.policy_path = HERE / 'S45C_ACCESS_POLICY.json'
        write(self.policy_path, self.policy)

    def read(self, rx, tx, start, end):
        self.require(rx, tx, start, end)
        path = (self.root / rx / f'Device{tx}_IQ.dat').resolve()
        if path != self.root / rx / f'Device{tx}_IQ.dat' or path.stat().st_size != 160_000_000:
            raise ValueError('Unexpected raw record path or size')
        with path.open('rb') as stream:
            stream.seek(start * 8)
            data = stream.read((end-start) * 8)
        import hashlib
        if len(data) != (end-start) * 8:
            raise ValueError('Incomplete guarded context')
        result = np.frombuffer(data, dtype='<c8').astype(np.complex128)
        if not np.isfinite(result).all():
            raise ValueError('Invalid IQ samples')
        self.reads += 1
        self.samples += len(result)
        row = dict(rx=rx, tx=tx, role='rx2_direction_source_physics', start_sample=start, stop_sample_exclusive=end,
                   complex_samples=len(result), window_sha256=hashlib.sha256(data).hexdigest(), policy_sha256=sha(self.policy_path))
        with self.log.open('a', encoding='utf-8', newline='\n') as stream:
            stream.write(json.dumps(row) + '\n')
        return result


def main():
    access = Rx2SourceAccess()
    manifest_path = ROOT / '07-wifi-osu/osu_data_manifest.json'
    records = read(manifest_path)['records']
    stored_split = read(ROOT / '07-wifi-osu/osu_registration.json')
    if stored_split['sample_rate'] != 1_000_000:
        raise ValueError('Unexpected OSU sampling rate')
    metadata, packets, results = [], [], []
    for record in records:
        rx, tx = record['rx'], record['tx']
        meta = access.root / rx / f'Device{tx}_IQ.sigmf-meta'
        if sha(meta) != record['metadata_sha256']:
            raise ValueError(f'OSU metadata digest mismatch: {rx}/{tx}')
        info = read(meta)['_metadata']
        cap = info['captures'][0]
        ann = info['annotations'][0]
        tx_id = ann['wines:transmitter']['ID']
        if str(tx_id['Transmitter ID']) != str(tx) or info['global']['core:sample_rate'] != '1 MS/s':
            raise ValueError(f'OSU identity/rate mismatch: {rx}/{tx}')
        metadata.append(dict(rx=rx, tx=tx, date=cap.get('core:date'), absolute_time=cap.get('core:time'),
                             datetime=cap.get('core:datetime'), record_transmission_id=tx_id.get('Transmission ID'),
                             per_packet_event_id_present=False, metadata_sha256=sha(meta)))
        for item in record['records']:
            start = item['start']
            role = next((name for name, lo, hi in [('train',0,10),('validation',10.5,14),('test',15,20)]
                         if lo * 1e6 <= start and start + 8192 <= hi * 1e6), None)
            if role:
                packets.append(dict(rx=rx, tx=tx, role=role, start=start, stop_exclusive=start + 8192,
                                    record_sha256=record['raw_sha256']))
        if rx != 'RX2':
            continue
        starts = [entry['start'] for entry in record['records'] if 128 <= entry['start'] and entry['start'] + 14*1024 + 128 <= 10_000_000][:3]
        if len(starts) != 3:
            raise ValueError(f'RX2 source coverage failed for TX {tx}')
        for start in starts:
            context = access.read(rx, tx, start - 128, start + 14*1024 + 128)
            x = context[128:-128]
            results.append(dict(rx=rx, tx=tx, archived_start_sample=start, trueib_retained_energy=retained_energy(x[:8192]), **joint_estimate(x)))
    events = event_and_split_audit(records)
    # Search only acquisition-related public/local project descriptions, not IQ files.
    directory = Path('D:/paper2')
    terms = r'(?i)gpsdo|unknown pps|time_source|tx timestamp|hardware timestamp|packet sequence|Diff_Receivers_Setup_Indoor_SameTx'
    cmd = ['rg', '-il', terms, 'scripts', 'inventory', 'external', '-g', '*.py', '-g', '*.json', '-g', '*.grc', '-g', '*.md', '-g', '*.txt']
    search = subprocess.run(cmd, cwd=directory, capture_output=True, text=True)
    if search.returncode not in (0, 1):
        raise RuntimeError(search.stderr)
    matches = search.stdout.splitlines()
    for row in events['source_timestamp_diagnostics']:
        neutral = next(h for h in row['ordinal_hypotheses'] if h['index_shift'] == 0)
        row['other_ordinals_with_mad_below_10_samples'] = [
            h['index_shift'] for h in row['ordinal_hypotheses'] if h['index_shift'] != 0 and h['residual_mad_samples'] < 10]
        row['zero_ordinal_mad_samples'] = neutral['residual_mad_samples']
    csv_write(HERE / 'S45C_RX2_PHYSICS.csv', results)
    csv_write(HERE / 'S45C_CAPTURE_METADATA.csv', metadata)
    csv_write(HERE / 'S45C_CANDIDATE_PACKETS.csv', packets)
    write(HERE / 'S45C_EVENT_AUDIT.json', events)
    counts = {rx: {role: sum(p['rx'] == rx and p['role'] == role for p in packets)
                   for role in ('train','validation','test')} for rx in ('RX1','RX2')}
    write(HERE / 'S45C_RESULT.json', dict(status='STOP_STRICT_S47_EVENT_ISOLATION_UNESTABLISHED', date='2026-12-01',
        rx2_source_windows=len(results), rx2_source_complex_samples=access.samples, target_iq_reads=0, formal_fits=0,
        consistency_pass=sum(v['diagnostic_gate'] for v in results),
        cfo_hz_range=[min(v['joint_cfo_hz'] for v in results),max(v['joint_cfo_hz'] for v in results)],
        retained_energy_range=[min(v['trueib_retained_energy'] for v in results),max(v['trueib_retained_energy'] for v in results)],
        retained_energy_median=float(np.median([v['trueib_retained_energy'] for v in results])),
        records_with_absolute_time=sum(bool(v['absolute_time'] or v['datetime']) for v in metadata),
        records_with_packet_ids=0, timestamps_verified=False, packet_ledger_role='Archived accepted crops, candidate only',
        candidate_packet_counts=counts, metadata_artifacts_review=matches, manifest_sha256=sha(manifest_path),
        access_log_sha256=sha(access.log), rate_hz=1_000_000, cfo_correction='none',
        shen_ce_preprocessing='Use RMS normalization then the common 62500 Hz half-band FFT mask, followed by native CIS and the 25-class residual encoder. HStem family applies the shared prefix internally exactly once.'))
    print(f'S45-C: {len(results)} RX2 source windows, {len(packets)} archived candidate crops, strict event isolation unestablished', flush=True)


if __name__ == '__main__':
    main()
