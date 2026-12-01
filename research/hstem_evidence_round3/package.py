"""Verify the round-three results and assemble a local evidence bundle."""
import csv
import json
from pathlib import Path
import shutil
import subprocess
import zipfile
from common import BASE, HERE, ROOT, read, sha


def main():
    old_paths = ['publication/tifs_hstem','26-long-patch-control','07-wifi-osu',
                 'research/s45b_physics_protocol','research/s46b_compute_matched_fr','research/s48_feature_stability']
    subprocess.run(['git','diff','--exit-code',BASE,'--',*old_paths],cwd=ROOT,check=True)
    stage = read(HERE/'S48A_EXECUTION.json')
    design = read(HERE/'S48A_FROZEN.json')
    assert stage['registration_sha256'] == sha(HERE/'S48A_FROZEN.json')
    assert stage['checkpoints'] == 12 and stage['unique_source_packets'] == 500 and stage['target_reads'] == 0
    for relative,digest in design['code_sha256'].items():
        assert sha(ROOT/relative)==digest
    assert read(HERE/'S46C_SMOKE.json')['protocol_sha256']==sha(HERE/'S46C_PROTOCOL.json')
    for relative,digest in read(HERE/'S46C_PROTOCOL.json')['code_sha256'].items():
        assert sha(ROOT/relative)==digest
    osu = read(HERE/'S45C_RESULT.json')
    assert osu['access_log_sha256']==sha(HERE/'S45C_ACCESS.jsonl')
    assert osu['target_iq_reads']==0 and osu['consistency_pass']==75
    with (HERE/'S45C_CANDIDATE_PACKETS.csv').open(encoding='utf-8') as stream:
        assert len(list(csv.DictReader(stream)))==3224
    files = {p.name:p for p in HERE.iterdir() if p.is_file() and p.suffix in ('.md','.py','.csv','.json','.jsonl','.txt')
             and p.name!='S46C_AUTHORIZATION.json'}
    for name,digest in stage['packet_margin_files'].items():
        item = HERE/'scratch'/'s48a'/name
        assert sha(item)==digest
        files['packet_margins/'+name] = item
    manifest = dict(baseline=BASE,head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        files={name:dict(sha256=sha(path),bytes=path.stat().st_size) for name,path in files.items()})
    output = Path('D:/crossatten/outputs')
    package = output/'HStem_TIFS_Evidence_Round3.zip'
    temporary = package.with_suffix('.tmp')
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as archive:
        for name,path in sorted(files.items()):
            archive.write(path,name)
        archive.writestr('DELIVERY_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(temporary) as archive:
        assert archive.testzip() is None
    temporary.replace(package)
    for name in ('S46C_STATUS.zh-CN.md','S45C_PROTOCOL.zh-CN.md','S48A_REPORT.zh-CN.md'):
        shutil.copy2(HERE/name,output/name)
    package.with_suffix('.zip.sha256').write_text(f'{sha(package)}  {package.name}\n',encoding='ascii')
    print(f'{package}: {len(files)} verified files, {package.stat().st_size:,} bytes',flush=True)


if __name__=='__main__':
    main()
