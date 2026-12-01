"""Package research audit/registration artifacts without IQ, weights or private reviews."""
from pathlib import Path
import hashlib,json,shutil,subprocess,zipfile
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];PAPER=ROOT/'publication/tifs_hstem';OUT=Path('D:/crossatten/outputs')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    baseline=json.loads((HERE/'FROZEN_EVIDENCE_BASELINE.json').read_text(encoding='utf-8'))
    assert all(sha(PAPER/n)==h for n,h in baseline['figure_data'].items())
    for row in baseline['evidence_pins'].values():
        b=subprocess.check_output(['git','show',row['commit']+':'+row['path']],cwd=ROOT)
        assert hashlib.sha256(b).hexdigest()==row['sha256']
    files={}
    for dirname in ('s45_data_protocol','s46_compute_matched','s47_independent_lora'):
        for p in (ROOT/'research'/dirname).iterdir():
            if p.is_file() and (p.suffix in ('.py','.md','.json','.csv') or p.name in ('.gitattributes','.gitignore')):files[p.relative_to(ROOT).as_posix()]=p
    for dirname in ('lib','configs','13-mixer-cfo-mechanisms','15-hstem-attribution','21-hstem-mechanisms','26-long-patch-control','24-lora-external-audit'):
        base=ROOT/dirname
        paths=base.rglob('*.py') if dirname=='lib' else base.glob('*.py')
        for p in paths:files[p.relative_to(ROOT).as_posix()]=p
        if dirname=='configs':
            for p in base.glob('*.json'):files[p.relative_to(ROOT).as_posix()]=p
    for n in ('24-lora-external-audit/phase2/models.py','26-long-patch-control/registration.json',
              '07-wifi-osu/osu_inventory.json','07-wifi-osu/osu_detection_counts.csv','07-wifi-osu/osu_data_manifest.json','07-wifi-osu/osu_registration.json'):
        files[n]=ROOT/n
    for n in ('OOB_REVIEW_RISK_MAPPING.zh-CN.md','OOB_STATUS.json','PRIOR_WORK_DISCLOSURE.md','RELATED_MANUSCRIPT_DISCLOSURE.zh-CN.md',
              'SUBMISSION_REVIEW.zh-CN.md','COVER_LETTER.md','cover_letter.tex'):
        files['publication/tifs_hstem/'+n]=PAPER/n
    for dirname in ('s45_data_protocol','s46_compute_matched','s47_independent_lora'):
        for p in (ROOT/'research'/dirname).iterdir():
            if p.is_file() and p.suffix in ('.md','.json','.csv'):
                name=dirname[:3].upper()+'_REGISTRATION.draft.json' if p.name=='registration.draft.json' else p.name
                shutil.copy2(p,OUT/name)
    shutil.copy2(PAPER/'OOB_REVIEW_RISK_MAPPING.zh-CN.md',OUT/'OOB_REVIEW_RISK_MAPPING.zh-CN.md')
    overleaf=OUT/'HStem_TIFS_Overleaf_PostReview.zip';assert overleaf.exists();files[overleaf.name]=overleaf
    manifest=dict(baseline_commit=baseline['baseline_commit'],packaged_worktree_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        frozen_figure_input_files=len(baseline['figure_data']),frozen_evidence_pins=len(baseline['evidence_pins']),
        scientific_training_fits=0,scientific_model_inference=0,source_iq_windows_decoded=75,target_iq_samples_decoded=0,
        raw_integrity_bytes=8000000000,protected_metadata_access_incident='research/s45_data_protocol/METADATA_ACCESS_NOTE.zh-CN.md',
        files={name:dict(bytes=p.stat().st_size,sha256=sha(p)) for name,p in sorted(files.items())})
    dest=OUT/'HStem_TIFS_S45_S47_FirstRound.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,p in sorted(files.items()):
            assert not any(part in ('private','__pycache__','runs') for part in Path(name).parts)
            z.write(p,name)
        z.writestr('DELIVERY_MANIFEST.json',json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
        z.writestr('README.zh-CN.md',(HERE/'README_FIRST_ROUND.zh-CN.md').read_text(encoding='utf-8'))
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        for name,r in manifest['files'].items():assert hashlib.sha256(z.read(name)).hexdigest()==r['sha256']
    dest.with_suffix('.zip.sha256').write_text(sha(dest)+'  '+dest.name+'\n',encoding='ascii')
    (OUT/'S45_S47_DELIVERY_MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(f'{dest}: {dest.stat().st_size/2**20:.2f} MiB; frozen inputs unchanged; no raw IQ/weights/private reviews.',flush=True)

if __name__=='__main__':main()
