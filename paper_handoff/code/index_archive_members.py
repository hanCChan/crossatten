"""Index the existing S65 ZIP metadata without opening checkpoint or IQ payloads."""
import hashlib, json, zipfile
from collections import Counter
from pathlib import Path
from collect_evidence import OUT, write_csv, write_json

def main():
    manifest=json.loads((OUT/'sources/research/s65_external_audit/evidence/EXECUTION_ARCHIVE.json').read_text(encoding='utf-8'))
    assert manifest['raw_IQ_included'] is False
    rows=[]; receipts=[]; all_declared=None
    for part in manifest['parts']:
        path=Path(part['path'])
        assert path.stat().st_size==part['bytes']
        with zipfile.ZipFile(path) as archive:
            payload=archive.read('FILES.json')
            declared={entry['archive_path']:entry for entry in json.loads(payload)['files']}
            if all_declared is None:all_declared=declared
            assert declared==all_declared
            for entry in archive.infolist():
                if entry.is_dir() or entry.filename=='FILES.json':continue
                expected=declared[entry.filename]
                assert entry.file_size==expected['bytes']
                ext=Path(entry.filename).suffix.lower()
                kind='checkpoint' if ext in ('.pt','.pth','.ckpt') else ('prediction' if 'pred' in entry.filename.lower() else 'log_or_metadata')
                rows.append(dict(part=part['part'],archive_name=path.name,archive_sha256=part['sha256'],
                    member_path=entry.filename,member_bytes=entry.file_size,CRC32=f'{entry.CRC:08x}',
                    member_sha256_declared=expected['sha256'],kind=kind))
            count=sum(1 for row in rows if row['part']==part['part'])
            assert part['files']==count
            receipts.append(dict(part=part['part'],FILES_json_sha256=hashlib.sha256(payload).hexdigest(),members=count))
    assert len(rows)==len(all_declared)==manifest['files']
    assert {row['member_path'] for row in rows}==set(all_declared)
    write_csv('data/S65_ARCHIVE_MEMBER_INDEX.csv',rows)
    write_json('references/S65_ARCHIVE_MEMBER_INDEX_AUDIT.json',dict(status='PASS',
        scope='ZIP central directory and embedded FILES.json only; member SHA values are original declarations, not newly recomputed checkpoint hashes',
        outer_archive_verification='references/REMOTE_ARCHIVE_VERIFICATION.json',raw_IQ_payload_opened=False,
        members=len(rows),kind_counts=dict(Counter(row['kind'] for row in rows)),parts=receipts))
    print(json.dumps(dict(indexed_members=len(rows),kind_counts=dict(Counter(row['kind'] for row in rows)))))

if __name__=='__main__':main()
