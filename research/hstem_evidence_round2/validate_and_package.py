"""Validate evidence boundaries and package only second-round research artifacts."""
from pathlib import Path
import csv,hashlib,json,shutil,subprocess,zipfile
import pymupdf as fitz

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=Path('D:/crossatten/outputs')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def js(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
def provenance(folder,record):
    for name,expected in record.get('code_sha256',{}).items():assert sha(folder/name)==expected,(folder.name,name)

def main():
    baseline=read(HERE/'BASELINE.json')
    changed=[name for name,digest in baseline['frozen_files'].items() if sha(ROOT/name)!=digest]
    assert not changed,changed
    p45=ROOT/'research/s45b_physics_protocol';p46=ROOT/'research/s46b_compute_matched_fr';p48=ROOT/'research/s48_feature_stability'
    source=read(p45/'S45B_SOURCE_GATE.json');synthetic=read(p45/'S45B_SYNTHETIC_GATE.json');fractional=read(p45/'FRACTIONAL_TIMING_GATE.json')
    engineering=read(p46/'S46B_ENGINEERING_GATE.json');process=read(p46/'S46B_PROCESS_RESUME_GATE.json');compat=read(p46/'S47_FR_COMPATIBILITY_GATE.json');metrics=read(p48/'S48_SYNTHETIC_GATE.json')
    for folder,record in ((p45,source),(p45,synthetic),(p46,engineering),(p48,metrics)):provenance(folder,record)
    assert fractional['code_sha256']==sha(p45/'fractional_gate.py') and fractional['status']=='PASS'
    assert process['code_sha256']==sha(p46/'process_resume_gate.py') and process['status']=='PASS' and process['fresh_python_process']
    assert compat['code_sha256']==sha(p46/'compatibility_25.py') and compat['parameters']==135165
    assert source['source_windows']==75 and source['target_iq_reads']==0 and source['rx2_iq_reads']==0 and source['hdf_opens']==0
    assert source['diagnostic_consistency_pass']==75 and source['classifier_cfo_compensation']=='NONE'
    assert source['access_policy_sha256']==sha(p45/'access_policy.json')
    log=p45/(source['run_id']+'_ACCESS.jsonl');access=[json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()]
    assert len(access)==75 and sha(log)==source['access_log_sha256']
    assert all(r['rx']=='RX1' and 0<=r['start_sample']<r['end_sample_exclusive']<=10000000 for r in access)
    assert sum(r['complex_samples'] for r in access)==1094400
    cases=list(csv.DictReader((p45/'SYNTHETIC_CASES.csv').open(encoding='utf-8')))
    assert len(cases)==630 and sum(r['diagnostic_gate']=='False' for r in cases)==210
    assert synthetic['high_snr_gate_pass'] and len(fractional['noiseless_fractional_cases'])==30
    assert all(r['whole_model_parameters']==134190 and r['tokenizer_conv_macs']==42467328 and r['long_projection_rank']['rank']==64 for r in engineering['checks'])
    assert len(engineering['checks'])==6 and all(r['recovery']['optimizer_state_exact'] for r in engineering['checks'])
    assert engineering['permission_gate']['selected_partition_denials']==5
    assert metrics['constant_feature_collapse']['R'] is None and not metrics['constant_feature_collapse']['diagnostic_noncollapse_gate']
    assert metrics['class_permutation_classification_drop']['macro_f1_drop_pp']==100
    s46=read(p46/'registration.s46c.draft.json');s47=read(ROOT/'research/s47_independent_lora/registration.s46b-amendment.draft.json')
    assert s46['max_new_fits']==6 and s47['max_new_fits']==24 and len(s47['models'])==4
    assert all(r['status']=='DRAFT_NOT_AUTHORIZED' and not r['author_confirmed'] and not r['formal_training_authorized'] for r in (s46,s47))
    assert 'CM-LP-FR' in s47['models'] and 'Patch-Lite-MHA' not in s47['models']
    assert all(r['formal_fits']==0 for r in (source,synthetic,engineering,process,compat,metrics))
    plot=read(HERE/'figures/FIGURE_PROVENANCE.json')
    assert plot['code_sha256']==sha(HERE/'plot_audits.py')
    for name,digest in plot['source_files'].items():assert sha(ROOT/name)==digest
    figures={}
    for stem in ('S45B_physics_audit','S46B_support_audit'):
        pdf=HERE/'figures'/(stem+'.pdf')
        fonts=subprocess.check_output(['pdffonts',str(pdf)],text=True);assert 'Type 3' not in fonts
        with fitz.open(pdf) as doc:
            assert len(doc)==1 and not doc[0].get_images()
            doc[0].get_pixmap(dpi=120,alpha=False).save(HERE/'figures'/(stem+'_pdf_render.png'))
            figures[stem]=dict(pages=1,width_pt=doc[0].rect.width,height_pt=doc[0].rect.height,raster_images=0,type3_fonts=0,pdf_sha256=sha(pdf))
    decisions=dict(client_date='2026-12-01',baseline_commit=baseline['baseline_commit'],
        frozen_existing_files_checked=len(baseline['frozen_files']),frozen_existing_files_byte_identical=True,
        formal_training_fits=0,scientific_classifier_inference=0,source_iq_windows_decoded=75,source_complex_samples_decoded=1094400,
        target_iq_reads=0,rx2_waveform_reads=0,hdf_opens=0,
        synthetic_physics_cases=630,fractional_timing_cases=30,source_diagnostic_consistency_pass='75/75',
        s46_unique_candidates=1,s46_initializations_checked=6,cuda_same_process_recovery_pass=True,fresh_python_process_recovery_pass=True,
        source_permission_tests_pass=True,s48_real_model_study_executed=False,
        recommendation=dict(S46='GO_FOR_AUTHOR_FREEZE_REVIEW_ONLY',S47='MODIFY_PHYSICAL_EVENT_PROTOCOL_BEFORE_FREEZE',
            S48='GO_DESIGN_AND_METRICS_ONLY',total_cfo_removal='STOP_AS_UNVALIDATED_DEFAULT'),figures=figures)
    js(HERE/'ROUND2_VALIDATION.json',decisions)
    files={}
    for base in (HERE,p45,p46,p48):
        for p in base.rglob('*'):
            if not p.is_file() or any(v in ('scratch','__pycache__','private') for v in p.relative_to(base).parts):continue
            if p.suffix in ('.py','.json','.jsonl','.csv','.md','.txt','.pdf','.svg','.png') or p.name in ('.gitattributes','.gitignore'):
                files[p.relative_to(ROOT).as_posix()]=p
    for name in ('research/s47_independent_lora/S47_ROUND2_AMENDMENT.zh-CN.md','research/s47_independent_lora/registration.s46b-amendment.draft.json'):
        files[name]=ROOT/name
    for directory in ('lib','configs','13-mixer-cfo-mechanisms','15-hstem-attribution','21-hstem-mechanisms','26-long-patch-control'):
        base=ROOT/directory
        for p in (base.rglob('*.py') if directory=='lib' else base.glob('*.py')):files[p.relative_to(ROOT).as_posix()]=p
        if directory=='configs':
            for p in base.glob('*.json'):files[p.relative_to(ROOT).as_posix()]=p
    for name in ('research/s46_compute_matched/model.py','research/s47_independent_lora/compatibility_gate.py',
        '24-lora-external-audit/phase2/models.py','24-lora-external-audit/s24_common.py','24-lora-external-audit/s24_dann.py',
        '26-long-patch-control/registration.json','07-wifi-osu/osu_data_manifest.json'):
        files[name]=ROOT/name
    manifest=dict(baseline_commit=baseline['baseline_commit'],packaged_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        validation=decisions,files={name:dict(sha256=sha(p),bytes=p.stat().st_size) for name,p in sorted(files.items())})
    OUT.mkdir(exist_ok=True);dest=OUT/'HStem_TIFS_Evidence_Round2.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,p in sorted(files.items()):
            assert '/private/' not in name and p.suffix not in ('.pt','.pth','.dat') and p.name!='token.txt'
            z.write(p,name)
        z.writestr('README.zh-CN.md',(HERE/'README.zh-CN.md').read_text(encoding='utf-8'))
        z.writestr('DELIVERY_MANIFEST.json',json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        for name,r in manifest['files'].items():assert hashlib.sha256(z.read(name)).hexdigest()==r['sha256']
    for p in (HERE/'CONTRIBUTION_EVIDENCE_PLAN.zh-CN.md',p45/'S45B_PHYSICAL_PROTOCOL_AUDIT.zh-CN.md',p46/'S46B_COMPUTE_MATCHED_DESIGN.zh-CN.md',p48/'S48_SOURCE_STUDY_DESIGN.zh-CN.md',HERE/'ROUND2_VALIDATION.json'):
        shutil.copy2(p,OUT/p.name)
    dest.with_suffix('.zip.sha256').write_text(sha(dest)+'  '+dest.name+'\n',encoding='ascii')
    print(f'{dest}: {dest.stat().st_size/2**20:.2f} MiB; {len(files)} verified files; {len(baseline["frozen_files"])} original files byte-identical; formal fits 0.',flush=True)

if __name__=='__main__':main()
