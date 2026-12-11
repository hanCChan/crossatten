"""Export a CPU-only, commit-pinned handoff; never import training modules or read IQ."""
from __future__ import annotations
import csv, hashlib, json, shutil, subprocess, statistics
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parent
BASE = "2a5a3c496cd173c42a1bfbc2933526d15c1b6711"
S61 = "research/s61_convergence/"
S65 = "research/s65_external_audit/"
S52 = "research/s52_balance/results/"
SOURCES = {}

def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def register(rel, live=False):
    if rel in SOURCES:return OUT/'sources'/rel
    source=ROOT/rel
    data=source.read_bytes()
    result=subprocess.run(['git','show',f'{BASE}:{rel}'],cwd=ROOT,capture_output=True)
    state='BASELINE_EXACT' if result.returncode==0 and result.stdout==data else 'LOCAL_WORKTREE_SNAPSHOT'
    if result.returncode==0 and result.stdout.replace(b'\r\n',b'\n')==data.replace(b'\r\n',b'\n') and state!='BASELINE_EXACT':
        state='BASELINE_CONTENT_EOL_ONLY'
    destination=OUT/'sources'/rel;destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(data)
    SOURCES[rel]=dict(path=rel,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),
                      baseline_commit=BASE,source_state=state)
    return destination

def rows(rel):
    with register(rel).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def read(rel):return json.loads(register(rel).read_text(encoding='utf-8'))
def write_json(rel,x):
    p=OUT/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def write_csv(rel,data):
    p=OUT/rel;p.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in data for k in r))
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(data)
def md(rel,s):
    p=OUT/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s.strip()+'\n',encoding='utf-8')

def main():
    for name in ('sources','figures','tables','references','reviews','data'): (OUT/name).mkdir(parents=True,exist_ok=True)
    core=rows(S61+'results/CROSS_DATASET_CORE_FR.csv')
    external=rows(S65+'results/FINAL_EXTERNAL_RESULTS.csv')
    osu=rows(S65+'results/OSU_EXTERNAL_SUMMARY.csv')
    counts=rows(S65+'results/FINAL_METHOD_COUNT_RECONCILIATION.csv')
    core_seal=read(S61+'evidence/FINAL_CORE_ALL_FITS_SEAL.json')
    osu_seal=read('research/s51_physics/results/final/S51_C_CHECKPOINT_SEAL.json')
    ext_seal=read(S65+'results/OSU_EXTERNAL_FITS_SEAL.json')
    final=[]
    def cell(dataset,task,method,acc,f1,sd,worst,source,kind,**extras):
        mapping=dict(TMC='Shen TMC 2024',TIFS22='Shen TIFS 2022',Federated='Shen Federated TIFS 2024',OSU='OSU LoRa',ManyRx='WiSig',ManySig='WiSig')
        row=dict(dataset=mapping[dataset],evaluation_entry=dataset,task=task,method=method,kind=kind,
            accuracy_pct=float(acc),macro_f1_pct=float(f1),accuracy_seed_sd_pp=float(sd) if sd!='' else '',
            worst_domain_accuracy_pct=float(worst) if worst!='' else '',
            worst_domain_definition='minimum domain mean across fixed seeds; domain types are not interchangeable',
            SD_scope='sample SD of three fixed seeds after within-seed domain/fold averaging',
            source_csv=source,source_sha256=SOURCES[source]['sha256'],source_commit=BASE,
            source_selector=f'{dataset}/{task}/{method}',**extras)
        final.append(row)
    for r in core:
        cell(r['dataset'],r['task'],r['method'],r['accuracy_pct'],r['macro_f1_pct'],r['SD_pp'],r['worst_unit_accuracy_pct'],
             S61+'results/CROSS_DATASET_CORE_FR.csv','HStem' if r['method']=='HStem' else 'internal_control',
             eligible=True,prediction_evidence=S61+'results/FINAL_CORE/EVALUATION_SEAL.json',
             training_registration=S61+'evidence/FINAL_CORE_REGISTRATION.json',weight_ledger='FIT_PROVENANCE_INDEX.csv')
    accepted={'PASS','PASS_WITH_DISCLOSED_ADAPTATION','PASS_WITH_ARCHIVE_LIMITATION'}
    for r in external:
        eligible=str(r['applicable']).lower()=='true' and all(r.get(k) in accepted for k in ('G1','G2','G3','G4','G5'))
        cell(r['dataset'],r['task'],r['method'],r['accuracy_pct'],r['macro_f1_pct'],r['seed_SD_pp'],r['worst_RX_accuracy_pct'],
             S65+'results/FINAL_EXTERNAL_RESULTS.csv','external',eligible=eligible,
             method_family_id=r['method_family_id'],paper_id=r['paper_id'],qualification=r['G3'],
             prediction_evidence=r['metric_source']+'; '+r['evidence'],
             training_registration='FIT_PROVENANCE_INDEX.csv; sources/'+S65+'evidence/REGISTRATION_v2.json',
             weight_ledger='FIT_PROVENANCE_INDEX.csv',missing_weights_disclosed=r['missing_weights_disclosed'])
    per_osu=rows(S65+'results/OSU_FINAL_METHOD_RESULTS.csv')
    for r in osu:
        original=r['method'];name={'HStem-A2':'HStem','A2-FR':'FR','A2-Long-Patch':'Long-Patch'}.get(original,original)
        matching=[p for p in per_osu if p['method']==original]
        worst=min(float(p['accuracy_mean_pct']) for p in matching)
        cell('OSU','Location',name,r['equal_location_seed_accuracy_pct'],r['equal_location_seed_macro_f1_pct'],r['seed_accuracy_sd_pp'],worst,
             S65+'results/OSU_EXTERNAL_SUMMARY.csv','HStem' if name=='HStem' else 'internal_control' if r['method_family_id']=='ours' else 'external',
             eligible=True,method_family_id=r['method_family_id'],prediction_evidence=S65+'results/OSU_FINAL_COMPARISON_SEAL.json',
             training_registration=S65+'evidence/OSU_EXTERNAL_BASELINE_REGISTRATION_v2.json; research/s51_physics/results/S51_SELECTED_RECIPE.json',weight_ledger='FIT_PROVENANCE_INDEX.csv')
    write_csv('FINAL_EXPERIMENT_RESULTS.csv',final)
    eight=[]
    order=[('TMC','CR'),('TIFS22','Channel'),('Federated','CR'),('OSU','Location'),('ManyRx','CR'),('ManyRx','CRD'),('ManySig','CR'),('ManySig','CRD')]
    for dataset,task in order:
        cells=[r for r in final if (r['evaluation_entry'],r['task'])==(dataset,task)]
        h=next(r for r in cells if r['method']=='HStem');fr=next(r for r in cells if r['method']=='FR')
        best=max((r for r in cells if r['kind']=='external' and r['eligible']),key=lambda r:r['accuracy_pct'])
        eight.append(dict(evaluation_entry=dataset,task=task,HStem_accuracy_pct=h['accuracy_pct'],HStem_macro_f1_pct=h['macro_f1_pct'],
            HStem_seed_sd_pp=h['accuracy_seed_sd_pp'],FR_accuracy_pct=fr['accuracy_pct'],
            structural_delta_pp=h['accuracy_pct']-fr['accuracy_pct'],strongest_external=best['method'],
            external_accuracy_pct=best['accuracy_pct'],external_delta_pp=h['accuracy_pct']-best['accuracy_pct']))
    write_csv('data/EIGHT_TASK_COMPARISON.csv',eight)
    assert len({r['dataset'] for r in final})==5 and len(eight)==8
    assert sum(r['external_delta_pp']>0 for r in eight)==7
    assert sum(r['structural_delta_pp']>0 for r in eight)==5
    frozen_eight=rows(S65+'results/FINAL_EIGHT_TASK_SUMMARY.csv')
    for actual,expected in zip(eight,frozen_eight,strict=True):
        assert abs(actual['HStem_accuracy_pct']-float(expected['HStem_accuracy_pct']))<.001
        assert abs(actual['external_accuracy_pct']-float(expected['strongest_external_accuracy_pct']))<.001
        assert actual['strongest_external']==expected['strongest_external_method']
    for r in counts:
        dataset=r['evaluation_entry']
        actual={x['method'] for x in final if x['evaluation_entry']==dataset and x['kind']=='external' and x['eligible']}
        assert len(actual)==int(r['qualified_method_configurations']),(dataset,actual)
        assert actual=={x.strip() for x in r['method_configuration_names'].split(';')},(dataset,actual)
    fits=[]
    def add_fit(item,source,dataset=None):
        j=item.get('job',item);art=item.get('sealed_sha256',item.get('artifacts',{}))
        models={k:v for k,v in art.items() if k.endswith(('.pt','.pth','.h5','.keras'))}
        entry=dataset or j.get('dataset','OSU');entry='Federated' if entry.startswith('Fed_') else entry
        method=j.get('method',j.get('arm','FR' if j.get('control') else 'HStem'))
        method={'HStem-MHA':'HStem','CM-LP-FR-MHA':'FR','Long-Patch-MHA':'Long-Patch','CM-LP-MHA':'Long-Patch',
                'FAN-stage1':'FAN','IB-RFF-stage2':'IB-RFF'}.get(method,method)
        if j.get('augmentation')=='A2-no-CFO':method+='-A2-no-CFO'
        fits.append(dict(evaluation_entry=entry,method=method,
            seed=j.get('seed_label',j.get('seed','')),fold=j.get('fold',''),fit_id=j.get('id',item.get('job_id','')),
            epochs_completed=item.get('epochs_completed',''),model_sha256=';'.join(models.values()),
            model_names=';'.join(models),registration_sha256=item.get('phase_registration_sha256',item.get('registration_sha256','')),
            seal_path=source,seal_sha256=SOURCES[source]['sha256'],source_commit=BASE,
            local_checkpoint_path=j.get('reuse_checkpoint',item.get('reused_origin','')),
            verification_scope='registered hash; see frozen reuse audit for previous local byte verification'))
    for f in core_seal['fits']:add_fit(f,S61+'evidence/FINAL_CORE_ALL_FITS_SEAL.json')
    for f in osu_seal['fits']:add_fit(f,'research/s51_physics/results/final/S51_C_CHECKPOINT_SEAL.json','OSU')
    for f in ext_seal['fits']:add_fit(f,S65+'results/OSU_EXTERNAL_FITS_SEAL.json','OSU')
    for rel in (S61+'evidence/EXTERNAL_ALL_FITS_SEAL.json',S52+'OSU_CFO_ABLATION_FITS_SEAL.json'):
        for f in read(rel)['fits']:add_fit(f,rel)
    for rel,entry in [('research/s53_shen_tifs2022/evidence/S53_ACTIVE_CHECKPOINT_SEAL.json','TIFS22'),
                      ('research/s50_osu_ma/results/S50_CHECKPOINT_SEAL.json','OSU')]:
        for f in read(rel)['fits']:
            # Only the Ma arm from historical S50 is reused in the frozen main OSU comparison.
            if entry=='OSU' and 'Ma' not in f['job']['arm']:continue
            add_fit(f,rel,entry)
    legacy=rows(S61+'evidence/BASELINE_REUSE_FITS.csv')
    for r in legacy:
        weight=Path(r['weight_path']);available=weight.is_file()
        method={'FAN-stage1':'FAN','IB-RFF-stage2':'IB-RFF'}.get(r['method'],r['method'])
        fits.append(dict(evaluation_entry=r['dataset'],method=method,seed=r['seed'],fold=r['fold'],
            fit_id=Path(r['evidence_folder']).name,model_sha256=digest(weight) if available else '',
            local_checkpoint_path=str(weight),seal_path=S61+'evidence/BASELINE_REUSE_FITS.csv',source_commit=BASE,
            weight_available_now=available,previous_hash_match=r['weight_hash_matches_seal'],
            verification_scope='current local byte SHA-256; previous seal-match flag retained; unavailable weights not reconstructed'))
    for p in sorted((ROOT/'research/s60_external/fit_logs').glob('*/result.json')):
        rel=p.relative_to(ROOT).as_posix();add_fit(read(rel),rel,'Federated')
    # Historical fits retain concrete folder evidence; unavailable weights stay explicit.
    source_qual=rows(S65+'results/SOURCE_TRAINING_QUALIFICATION.csv')
    for r in source_qual:
        p=Path(r['evidence']);p=p/'result.json' if p.is_dir() else p
        data={}
        if p.is_file() and p.suffix=='.json':
            try:data=json.loads(p.read_text(encoding='utf-8'))
            except (ValueError,OSError):pass
        art=data.get('sealed_sha256',{})
        hashes=[v for k,v in art.items() if k.endswith(('.pt','.pth','.h5','.keras'))]
        fits.append(dict(evaluation_entry=r['dataset'],method=r['method'],seed=r['seed'],fold=r['fold'],
            fit_id=data.get('job',{}).get('id',p.parent.name),epochs_completed=r['epochs_completed'],
            model_sha256=';'.join(hashes),seal_path=str(p),source_commit=BASE,
            registration_sha256=data.get('registration_sha256',data.get('provenance',{}).get('registration','')),
            verification_scope='historical source qualification ledger; empty hash means unavailable, never inferred',
            qualification=r['G3']))
    write_csv('FIT_PROVENANCE_INDEX.csv',fits)
    for r in final:
        matches=[f for f in fits if f['evaluation_entry']==r['evaluation_entry'] and f['method']==r['method']]
        hashes=sorted({h for f in matches for h in f.get('model_sha256','').split(';') if h})
        r['checkpoint_sha256_values']=';'.join(hashes)
        r['checkpoint_binding_status']='HASH_LEDGER_MATCHED' if hashes else 'NOT_EXTRACTED_FROM_LEGACY_LEDGER_SEE_DISCLOSURE'
        r['fit_provenance_rows']=len(matches)
    write_csv('FINAL_EXPERIMENT_RESULTS.csv',final)
    # All current prediction containers are hashed without loading arrays or performing inference.
    predictions=[]
    seen=set()
    for folder in (ROOT/(S61+'results/FINAL_CORE'),ROOT/(S65+'results/predictions')):
        for p in sorted(folder.rglob('*')):
            if not p.is_file() or p.suffix not in ('.npz','.csv'):continue
            seen.add(str(p.resolve()))
            predictions.append(dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=digest(p),commit=BASE))
    historic_wifi=rows(S65+'results/HISTORICAL_WIFI_RECOMPUTED_METRICS.csv')
    for raw in sorted({r['evidence'] for r in historic_wifi}):
        p=Path(raw)
        if str(p.resolve()) in seen:continue
        seen.add(str(p.resolve()))
        predictions.append(dict(path=raw,bytes=p.stat().st_size if p.exists() else '',sha256=digest(p) if p.exists() else '',
                                commit=BASE,scope='historical preserved prediction scores; empty digest explicitly unavailable'))
    for rel in (S65+'results/OSU_EXTERNAL_PREDICTIONS.csv',S52+'OSU_CFO_ABLATION_PREDICTIONS.csv'):
        p=register(rel);predictions.append(dict(path=rel,bytes=p.stat().st_size,sha256=digest(p),commit=BASE))
    write_csv('PREDICTION_FILE_INDEX.csv',predictions)
    metadata=read(S65+'evidence/FINAL_HSTEM_ACTUAL_MODEL_METADATA.json')
    layers=[]
    for dataset,model in metadata['models'].items():
        rf,jump=11,1
        for layer in model['actual_stages']:
            rf+=(layer['kernel']-1)*jump;jump*=layer['stride']
            layers.append(dict(**layer,nominal_five_view_support=rf,jump=jump,activation='BN/GELU' if layer['stage']<4 else 'affine',
                               metadata_source=S65+'evidence/FINAL_HSTEM_ACTUAL_MODEL_METADATA.json'))
    write_csv('data/ACTUAL_HSTEM_LAYERS.csv',layers)
    ablation=rows(S61+'results/MAIN_DATASET_ABLATIONS.csv');write_csv('data/FINAL_ABLATIONS.csv',ablation)
    efficiency=rows(S61+'results/FINAL_INFERENCE_EFFICIENCY.csv');write_csv('data/CORE_EFFICIENCY.csv',efficiency)
    write_csv('data/OSU_COMPARISON.csv',per_osu)
    for rel in (S52+'OSU_CFO_ABLATION_SUMMARY.csv',S52+'OSU_CFO_ABLATION_SITE_SUMMARY.csv',S52+'OSU_CFO_ABLATION_OFFICE_TX1_TX7.csv',S52+'OSU_CFO_ABLATION_PER_SEED_SITE.csv',S52+'OSU_CFO_ABLATION_REPORT.zh-CN.md'):
        register(rel)
    import sys
    sys.path.insert(0,str(ROOT/'publication/tifs_hstem'))
    from build_tables import read_inputs
    historic,origins=read_inputs()
    for key in ('kernel_controls','structure','factorial','method_geometry'):
        write_json('data/HISTORICAL_'+key.upper()+'.json',dict(origin=origins[key],values=historic[key]))
    extra=[S61+'evidence/FINAL_MODEL_CONFIG.json',S61+'evidence/FINAL_CORE_REGISTRATION.json',S61+'results/EFFICIENCY_PROTOCOL.json',
        S61+'evidence/ABLATION_ALL_FITS_SEAL.json',S61+'evidence/ABLATION_REGISTRATION.json',S61+'evidence/EXTERNAL_REGISTRATION.json',
        S65+'evidence/REGISTRATION_v2.json',S65+'evidence/UNIFIED_PROTOCOL_ACCEPTANCE_v3.json',S65+'acceptance_policy.py',S65+'evidence/OSU_EXTERNAL_BASELINE_REGISTRATION_v2.json',
        S65+'evidence/FROZEN_REUSE_VERIFICATION.json',S65+'evidence/EXECUTION_ARCHIVE.json',S65+'evidence/LOCAL_ARCHIVE_VERIFICATION.json',
        S65+'results/OSU_FINAL_COMPARISON_SEAL.json',S65+'results/OSU_EXTERNAL_EVALUATION_SEAL.json',
        S65+'results/OSU_SCOPE_AUDIT.csv',S65+'evidence/S49_22TX_ARCHIVE_VERIFICATION.json',S65+'evidence/S50_ARCHIVE_VERIFICATION.json',
        S65+'results/HISTORICAL_LORA_RECOMPUTED_METRICS.csv',S65+'results/HISTORICAL_WIFI_RECOMPUTED_METRICS.csv',
        S65+'results/HISTORICAL_WIFI_ARTIFACT_AUDIT.csv',S65+'results/ASKNET_SOURCE_TRAINING_REVIEW.csv',
        S65+'results/BASELINE_PAPER_REGISTRY.csv',S65+'results/FINAL_COST_MEASUREMENT_COVERAGE.csv',
        S65+'results/INFERENCE_COSTS.csv',S65+'results/MODEL_COST_ACCOUNTING.csv',S65+'results/OSU_INFERENCE_EFFICIENCY.csv',
        S65+'results/OSU_NEURAL_MAC_ACCOUNTING.csv',S61+'results/FINAL_CORE/EVALUATION_SEAL.json',
        S61+'results/FINAL_CORE/RX_METRICS.csv',S52+'OSU_CFO_ABLATION_EVALUATION_SEAL.json',
        'research/s60_depth/S60B_RESULTS.zh-CN.md','research/s60_depth/S60C_RESULTS.zh-CN.md',
        'research/s51_physics/results/final/S51_C_RESULTS.zh-CN.md','research/s52_balance/results/S52_REPORT.zh-CN.md',
        'research/s61_convergence/core_models.py','13-mixer-cfo-mechanisms/models.py','research/s51_physics/physical.py',
        '21-hstem-mechanisms/summary.json','21-hstem-mechanisms/README.zh-CN.md',
        S52+'OSU_CFO_ABLATION_GITHUB_ARCHIVE_STATUS.json',
        '22-mechanism-closure/RESULTS.zh-CN.md','22-mechanism-closure/s22_models.py','21-hstem-mechanisms/s21_models.py',
        'publication/tifs_hstem/main.tex','publication/tifs_hstem/supplement.tex','publication/tifs_hstem/references.bib']
    for rel in extra:
        if (ROOT/rel).exists():register(rel)
    write_json('data/HANDOFF_DATA.json',dict(base_commit=BASE,results=final,eight_tasks=eight,counts=counts,model_metadata=metadata))
    write_json('SOURCE_INDEX.json',SOURCES)
    write_csv('tables/METHOD_COUNTS.csv',counts)
    # Missing fields are retained and explained rather than filled with zeros.
    gaps=[dict(entry=r['evaluation_entry'],task=r['task'],method=r['method'],field=k,reason='NOT_REPORTED_IN_FROZEN_SOURCE')
          for r in final for k in ('accuracy_seed_sd_pp','worst_domain_accuracy_pct') if r[k]=='']
    write_csv('data/UNREPORTED_FIELDS.csv',gaps)
    write_csv('data/EVIDENCE_CONFLICTS.csv',[
        dict(source=S65+'results/OSU_SCOPE_AUDIT.csv',field='Current_final_main_table_OSU_coverage',state='STALE_SNAPSHOT',resolution='Use S51-C and OSU_FINAL_COMPARISON_SEAL'),
        dict(source=S61+'evidence/FINAL_MODEL_CONFIG.json',field='WiSig derived geometry',state='SUPERSEDED_METADATA',resolution='Use FINAL_HSTEM_ACTUAL_MODEL_METADATA'),
        dict(source=S61+'evidence/FINAL_MODEL_CONFIG.json',field='protected_RX_confirmation_complete=false',state='FREEZE_PRECEDES_CONFIRMATION',resolution='Use later FROZEN_REUSE_VERIFICATION'),
        dict(source='attachment BN/GELU completion claim',field='S21 H3 NoGELU',state='NOT_EXECUTED',resolution='S21 H3_executed=false; no final-A2 isolated GELU result asserted')])
    write_json('reviews/DATA_VALIDATION.json',dict(status='PASS',rows=len(final),tasks=8,datasets=5,
        positive_external_comparisons=7,positive_FR_comparisons=5,fits_indexed=len(fits),prediction_files_hashed=len(predictions),
        missing_fields=len(gaps),new_training_fits=0,target_IQ_opened=False,formal_manuscript_modified=False))
    print(json.dumps(dict(result_rows=len(final),sources=len(SOURCES),fits=len(fits),prediction_files=len(predictions))))

if __name__=='__main__':main()
