"""Export reviewed S55 evidence; never overwrite the initial frozen archive."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import file_digest
import json,subprocess

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
EXEC=Path('D:/crossatten/.execution-s55')

def sha(p):
    with Path(p).open('rb') as f:return file_digest(f,'sha256').hexdigest()

def main():
    target=Path('D:/crossatten/outputs/S55_RESULTS_REVIEWED.zip')
    assert not target.exists(),'Preserve the delivered reviewed archive'
    status=json.loads((HERE/'evidence/S55_EXECUTION_STATUS.json').read_text(encoding='utf-8'))
    assert status['status']=='COMPLETE'
    seal=json.loads((HERE/'evidence/S55_FIT_SEAL.json').read_text(encoding='utf-8'));assert len(seal['fits'])==72
    paths={}
    for p in HERE.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':
            paths['research/s55_wisig_hstem/'+p.relative_to(HERE).as_posix()]=p
    registration=json.loads((HERE/'evidence/S55_REGISTRATION.json').read_text(encoding='utf-8'))
    for name,checksum in registration['code_sha256'].items():
        p=Path(name);relative=p.resolve().relative_to(ROOT.resolve())
        assert p.suffix=='.py' and sha(p)==checksum
        paths['frozen_code/'+relative.as_posix()]=p
    for item in seal['fits']:
        folder=EXEC/'runs'/item['job']['id']
        for name in ('model.pt','result.json','history.csv','config.json'):
            p=folder/name
            if name in item['sealed_sha256']:assert sha(p)==item['sealed_sha256'][name]
            paths['runs/'+item['job']['id']+'/'+name]=p
    predictions=sorted((EXEC/'predictions').glob('*.npz'));assert len(predictions)==144
    for p in predictions:paths['predictions/'+p.name]=p
    for p in EXEC.glob('*.log'):paths['logs/'+p.name]=p
    paths['logs/ACCESS.jsonl']=EXEC/'ACCESS.jsonl'
    initial=Path('D:/crossatten/outputs/S55_RESULTS.zip')
    assert sha(initial)==initial.with_suffix('.zip.sha256').read_text().split()[0]
    manifest=dict(status='COMPLETE_REVIEWED',git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        training_stages=72,prediction_files=144,original_model_predictions_preserved=True,
        initial_archive_sha256=sha(initial),raw_IQ_included=False,requires_repository_and_registered_raw_data_for_retraining=True,files=[])
    with ZipFile(target,'w',ZIP_DEFLATED,compresslevel=3) as z:
        for name,p in sorted(paths.items()):
            z.write(p,'S55_RESULTS_REVIEWED/'+name)
            manifest['files'].append(dict(path=name,bytes=p.stat().st_size,sha256=sha(p)))
        z.writestr('S55_RESULTS_REVIEWED/PACKAGE_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    with ZipFile(target) as z:
        for item in manifest['files']:
            with z.open('S55_RESULTS_REVIEWED/'+item['path']) as f:
                assert file_digest(f,'sha256').hexdigest()==item['sha256']
    target.with_suffix('.zip.sha256').write_text(sha(target)+'  '+target.name+'\n',encoding='utf-8')
    print(json.dumps(dict(path=str(target),bytes=target.stat().st_size,sha256=sha(target),verified_members=len(manifest['files'])),indent=2))

if __name__=='__main__':main()
