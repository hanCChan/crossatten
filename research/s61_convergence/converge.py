"""Finite main-dataset ablations, source-only waveform screening, then final freeze."""
from c61_common import *
import engine as e
from core_models import s,torch,np,configuration,hierarchy
import pandas as pd,math,shutil


VARIANTS=dict(no_BN={'use_bn':False},no_GELU={'use_gelu':False},MHA0={'backend_depth':0},MHA1={'backend_depth':1},MHA3={'backend_depth':3},
    token16={'token_count':16},token64={'token_count':64},no_CFO={'augmentation':'no_CFO'},no_phase={'augmentation':'no_phase'},
    no_channel={'augmentation':'no_channel'},two_view_AWGN={'augmentation':'two_view_AWGN'})


def parents():
    s.verified_seal('B');s.verified_seal('C')
    for phase in ('B','C'):
        out=s.OUT/phase;assert read(out/'VERIFICATION.json')['status']=='PASS'
        for file,h in read(out/'EVALUATION_SEAL.json')['files_sha256'].items():assert digest(out/file)==h
    return read(s.OUT/'B/DEPTH_DECISION.json')


def register():
    if REG.exists():
        p=read(REG)
        for file,h in p['code_sha256'].items():assert digest(file)==h,file
        for file,h in p['data_freeze_sha256'].items():assert digest(file)==h,file
        assert digest(HERE/'PROTOCOL.zh-CN.md')==p['protocol_sha256']
        return p
    assert read(PUB/'ENGINEERING.json')['status']=='PASS'
    check=read(PUB/'ENGINEERING.json')
    assert check['model_code_sha256']==digest(HERE/'core_models.py') and check['engine_code_sha256']==digest(HERE/'engine.py')
    write(REG,dict(status='FROZEN_AUTHORIZED',time=now(),authority='User supplied convergence roadmap and explicit historical reproduction reuse',
        registration_version=2,pre_formal_revision='Preserve frozen convolution groups across waveform adapters; no new S61 scientific fit has started',
        previous_registration_sha256=digest(PUB/'CONVERGENCE_REGISTRATION.json'),
        existing_S60_54_unchanged=True,S60BC_registration_sha256=digest(s.REG),
        protocol_sha256=digest(HERE/'PROTOCOL.zh-CN.md'),audit_sha256=digest(PUB/'REUSE_AUDIT.json'),
        WiSig_source_alignment_sha256=digest(PUB/'WISIG_ALIGNED_SPLITS.json'),
        additional_main_variants=VARIANTS,maximum_main_ablation_fits=72,source_only_WiSig_screen_fits=4,
        final_core_and_FR_cells=78,external_methods_minimum=4,external_methods_target=5,
        final_architecture_search_dataset='TMC development only',protected_data_access=False,
        post_freeze_protected_confirmation_authorized=True,maximum_final_recipe_component_fits=12,
        authority_attachment_sha256=digest(Path('C:/Users/HanChengcheng/.codex/attachments/69d460c5-6fbf-414c-b25a-608cb7ae2e27/已粘贴的文本.txt')),
        data_freeze_sha256={str(p):digest(p) for p in [s.old.original_data.FREEZE,ROOT/'research/s53_shen_tifs2022/evidence/S53_DATA_FREEZE.json',
            ROOT/'research/s55_wisig_hstem/evidence/S55_DATA_FREEZE.json',ROOT/'research/s59_cross_hardware/evidence/S59_DATA_FREEZE.json']},
        code_sha256={str(f):digest(f) for f in sorted(HERE.glob('*.py'))}))


def ablation_jobs():
    depth=int(parents()['selected']['arm'][1:]);base=configuration(depth);jobs=[]
    for ref in read(s.old.REG)['jobs']:
        for variant,changes in VARIANTS.items():
            c=dict(base,**changes);j=e.job('ABLATION','TMC',ref['fold'],ref['seed_label'],ref['seed'],c);j['variant']=variant;jobs.append(j)
        if depth!=4:
            j=e.job('ABLATION','TMC',ref['fold'],ref['seed_label'],ref['seed'],dict(base,augmentation='A'));j['variant']='A';jobs.append(j)
    return base,jobs


def run_ablations():
    register();base,jobs=ablation_jobs();e.train('ABLATION',jobs);e.evaluate('ABLATION',jobs);e.costs('ABLATION',jobs)
    if (PUB/'LORA_MODEL_FREEZE.json').exists():
        frozen=read(PUB/'LORA_MODEL_FREEZE.json');final_components(frozen);return frozen
    frame=pd.read_csv(OUT/'ABLATION/RX_METRICS.csv');candidates=[];sourcepaths={}
    # Original B depth decision remains frozen; D's architectural arms are sensitivity evidence.
    depth=base['depth'];b=pd.read_csv(s.OUT/'B/RX_METRICS.csv');a2=b[(b.arm=='H'+str(depth))&(b.recipe=='A2')].copy()
    rows=[]
    def add(mode,f,config,origins):
        rx=f.groupby('rx').accuracy_pct.mean();seed=f.groupby('seed').accuracy_pct.mean()
        candidates.append(dict(mode=mode,accuracy_pct=float(f.accuracy_pct.mean()),macro_f1_pct=float(f.macro_f1_pct.mean()),
            worst_rx_accuracy_pct=float(rx.min()),seed_SD_pp=float(seed.std()),config=config))
        sourcepaths[mode]=origins
    from reporting import entries
    add('A2',a2,base,[dict(job=j,path=j['path']) for j in entries('B') if j['arm']=='H'+str(depth)])
    for mode in ('no_CFO','no_phase','no_channel'):
        chosen=[j for j in jobs if j['mode']==mode];ids=[j['id'] for j in chosen]
        add(mode,frame[frame.id.isin(ids)],dict(base,augmentation=mode),[dict(job=j,path=str(RUNS/j['id']/'model.pt')) for j in chosen])
    if depth==4:
        c=pd.read_csv(s.OUT/'C/RX_METRICS.csv');add('A',c[(c.arm=='H4')&(c.recipe=='A')],dict(base,augmentation='A'),
            [dict(job=j,path=j['path']) for j in entries('C') if j['arm']=='H4' and j['recipe']=='A'])
    else:
        chosen=[j for j in jobs if j['mode']=='A'];add('A',frame[frame.id.isin([j['id'] for j in chosen])],dict(base,augmentation='A'),
            [dict(job=j,path=str(RUNS/j['id']/'model.pt')) for j in chosen])
    remaining=candidates
    for field in ('accuracy_pct','macro_f1_pct','worst_rx_accuracy_pct'):
        best=max(r[field] for r in remaining);remaining=[r for r in remaining if r[field]>=best-.2]
    best=min(r['seed_SD_pp'] for r in remaining);remaining=[r for r in remaining if r['seed_SD_pp']<=best+.2]
    chosen=min(remaining,key=lambda r:('A2','A','no_CFO','no_phase','no_channel').index(r['mode']))
    origins=sourcepaths[chosen['mode']]
    for item in origins:item['checkpoint_sha256']=digest(item['path'])
    freeze=dict(status='FROZEN_LORA_AWAITING_SOURCE_ONLY_WISIG_ADAPTATION',frozen_at=now(),config=chosen['config'],selection=chosen,
        candidates=candidates,selected_TMC_weights=origins,selected_on='TMC historical development only; no other dataset target used',
        B_depth_decision_sha256=digest(s.OUT/'B/DEPTH_DECISION.json'),D_all_fit_seal_sha256=digest(PUB/'ABLATION_ALL_FITS_SEAL.json'),
        C_factorial_sha256=digest(s.OUT/'C/FACTORIAL_EFFECTS.json'),protocol_sha256=digest(HERE/'PROTOCOL.zh-CN.md'))
    write(PUB/'LORA_MODEL_FREEZE.json',freeze)
    final_components(freeze)
    return freeze


def final_components(frozen):
    # A2 component ablations do not silently stand in for a different selected recipe.
    c=frozen['config']
    if c['augmentation']=='A2':return
    jobs=[]
    for ref in read(s.old.REG)['jobs']:
        for field in ('use_bn','use_gelu'):
            j=e.job('FINAL_COMPONENTS','TMC',ref['fold'],ref['seed_label'],ref['seed'],dict(c,**{field:False}))
            j['variant']='no_BN' if field=='use_bn' else 'no_GELU';jobs.append(j)
    e.train('FINAL_COMPONENTS',jobs);e.evaluate('FINAL_COMPONENTS',jobs)


def waveform_screen():
    frozen=read(PUB/'LORA_MODEL_FREEZE.json');c=frozen['config'];jobs=[]
    for dataset in ('ManyRx','ManySig'):
        seed=s.stable_seed('WiSig-paper-v1',dataset,0,2023)
        for mode in ('A2','W0'):jobs.append(e.job('WAVEFORM_SOURCE',dataset,0,2023,seed,c,mode=mode))
    e.train('WAVEFORM_SOURCE',jobs)  # Intentionally never calls e.evaluate here.
    if FINAL.exists():return read(FINAL)
    values={}
    for mode in ('A2','W0'):
        values[mode]=sum(e.verify_fit(j)['source_RX_equal_CE']/math.log(10 if j['dataset']=='ManyRx' else 6) for j in jobs if j['mode']==mode)/2
    selected=min(values,key=lambda mode:(values[mode],mode!='W0'))
    result=dict(status='FROZEN',frozen_at=now(),core_config=c,LoRa_training=c['augmentation'],WiSig_training=selected,
        unified_training_recipe_supported=selected=='A2' and c['augmentation']=='A2',
        cross_waveform_claim='same hierarchy, channels, token and MHA rules; stride/kernel/frontend are fixed waveform adaptations',
        LoRa_layers=hierarchy(c,'LoRa'),WiSig_layers=hierarchy(c,'WiSig'),
        physical_rules=dict(LoRa_FS=1000000,LoRa_CFO_bound_Hz=150,WiSig_FS=25000000,WiSig_CFO_bound_Hz=3750,WiSig_channel_delays_samples=[0,1,3],phase_bound_rad=math.pi),
        source_recipe_normalized_CE=values,source_screen_all_fit_seal_sha256=digest(PUB/'WAVEFORM_SOURCE_ALL_FITS_SEAL.json'),
        LoRa_freeze_sha256=digest(PUB/'LORA_MODEL_FREEZE.json'),registration_sha256=digest(REG),
        protected_RX_confirmation_complete=False,independent_generalization_proven=False,
        checkpoint_reuse='per-fit source protocol and exact model initialization verified; no target-score-based seed selection')
    write(FINAL,result);return result


def origins(final):
    """Return equivalence-qualified pointers; never copy the top target-scoring seed."""
    c=final['core_config'];mapping={}
    for item in read(PUB/'LORA_MODEL_FREEZE.json')['selected_TMC_weights']:
        j=item['job'];mapping['TMC',j['fold'],j['seed_label'],False]=item['path']
    mode=c['augmentation']
    if mode in ('A','A2'):
        for j in read(s.REG)['jobs']:
            if j['study']=='C' and j['arm']=='FR' and j['recipe']==mode:
                s.verify_fit(j);mapping['TMC',j['fold'],j['seed_label'],True]=str(s.RUNS/j['id']/'model.pt')
    # Reusing a checkpoint is allowed independently of changed HStem depth for an unchanged FR.
    if mode=='A2':
        import sys
        sys.path.insert(0,str(ROOT/'research/s53_shen_tifs2022'))
        import active_protocol as s53
        for j in s53.active_seal()['jobs']:
            if j['arm']=='CM-LP-FR-MHA' or (j['arm']=='HStem-MHA' and c['depth']==4):
                mapping['TIFS22',0,j['seed_label'],j['arm']=='CM-LP-FR-MHA']=str(s53.RUNS/j['id']/'model.pt')
        import s59
        for j in s59.verified_seal()['jobs']:
            if j['arm']=='CM-LP-FR-MHA' or (j['arm']=='HStem-MHA' and c['depth']==4):
                mapping['Fed_'+j['direction'],0,j['seed_label'],j['arm']=='CM-LP-FR-MHA']=str(s59.RUNS/j['id']/'model.pt')
    for j in read(PUB/'WAVEFORM_SOURCE_REGISTRATION.json')['jobs']:
        if j['mode']==final['WiSig_training']:mapping[j['dataset'],0,2023,False]=str(RUNS/j['id']/'model.pt')
    return mapping


def final_jobs():
    final=read(FINAL);assert final['status']=='FROZEN';c=final['core_config'];reuse=origins(final);jobs=[]
    refs=read(s.old.REG)['jobs']
    for dataset in ('TMC','TIFS22','Fed_N210_to_RTL','Fed_RTL_to_N210','ManyRx','ManySig'):
        if dataset=='TMC':units=[(j['fold'],j['seed_label'],j['seed']) for j in refs]
        elif dataset=='TIFS22':units=[(0,k,k) for k in (5101,5102,5103)]
        elif dataset.startswith('Fed_'):
            import s59
            units=[(0,j['seed_label'],j['seed']) for j in read(s59.REG)['jobs'] if j['direction']==dataset[4:] and j['arm']=='HStem-MHA']
        else:units=[(f,k,s.stable_seed('WiSig-paper-v1',dataset,f,k)) for f in range(4) for k in (2023,2024,2025)]
        for fold,label,seed in units:
            for control in (False,True):
                j=e.job('FINAL_CORE',dataset,fold,label,seed,c,control=control,mode=final['WiSig_training'] if dataset in ('ManyRx','ManySig') else c['augmentation'])
                key=dataset,fold,label,control
                if key in reuse:j['reuse_checkpoint']=reuse[key];j['reuse_checkpoint_sha256']=digest(reuse[key])
                jobs.append(j)
    assert len(jobs)==78;return jobs


def run_final():
    jobs=final_jobs();e.train('FINAL_CORE',jobs);e.evaluate('FINAL_CORE',jobs)


if __name__=='__main__':
    import sys
    {'register':register,'ablations':run_ablations,'waveform':waveform_screen,'final':run_final}[sys.argv[1]]()
