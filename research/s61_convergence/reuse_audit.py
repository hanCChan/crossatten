"""Read-only reuse qualification. Source learning, never target scores, controls eligibility."""
from c61_common import *
from statistics import mean
import math


def locate_weight(relative,names=('model.pt','best.pt','selected.pt')):
    bases=[ROOT,Path('D:/crossatten/stage_1'),Path('D:/crossatten/worktrees/s24-lora-external-audit')]
    for base in bases:
        for name in names:
            p=base/relative/name
            if p.is_file():return p
    return None


def learning(accuracy,classes,ce):
    return accuracy is not None and math.isfinite(ce) and accuracy>100/classes+5


def main():
    PUB.mkdir(parents=True,exist_ok=True);rows=[];bindings={}
    def bind(p):
        if Path(p).is_file():bindings[str(Path(p).resolve())]=digest(p)
    def record(dataset,method,fold,seed,acc,ce,folder,weight=None,weight_sha=None,scope='same historical task'):
        acc=None if acc is None else float(acc);ce=float(ce)
        classes=6 if dataset=='ManySig' else 10
        ok=learning(acc,classes,ce)
        for name in ('config.json','history.csv','history_attempt1.csv','metrics.json','result.json','target_metrics.json'):
            bind(folder/name)
        if weight is None:
            try:weight=locate_weight(folder.relative_to(ROOT))
            except ValueError:weight=next((folder/n for n in ('model.pt','best.pt','selected.pt') if (folder/n).is_file()),None)
        verified=False
        if weight is not None:
            actual=digest(weight);verified=weight_sha is not None and actual==weight_sha
            if weight_sha is not None and not verified:raise ValueError('Historical checkpoint hash mismatch: '+str(weight))
            bind(weight)
        rows.append(dict(dataset=dataset,method=method,fold=fold,seed=seed,source_accuracy_pct=acc,source_CE=ce,
            source_learning_verified=ok,structure_reusable=True,weight_path=str(weight) if weight else '',
            weight_hash_matches_seal=verified,checkpoint_reusable=bool(ok and verified),
            result_reuse_scope=scope if ok else 'preserve failed fit; not evidence of a successfully reproduced strong baseline',
            evidence_folder=str(folder)))
    # TMC native adaptations, not strict-IB duplicates or Gul FL pilot.
    for method,key in [('Shen-CE','ce'),('Shen-DANN','dann'),('FAN','fan'),('IB-RFF','ib'),('ASKNet','ask')]:
        for fold in (0,1):
            for seed in (201,202,203):
                p=ROOT/f'24-lora-external-audit/phase2/runs/{key}__native__f{fold}__s{seed}'
                m=read(p/'metrics.json');record('TMC',method,fold,seed,100*m['source_metrics']['tx_acc'],m['source_metrics']['tx_ce'],p,
                    weight_sha=m.get('checkpoint_sha256'),scope='P-H5x160 native; preserve original method recipe and precision disclosure')
    seal=read(ROOT/'research/s42_lora_baselines/evidence/FIT_SEAL.json');bind(ROOT/'research/s42_lora_baselines/evidence/FIT_SEAL.json')
    for m in seal['fits']:
        p=Path(f'D:/crossatten/.execution-s42/ma/f{m["fold"]}_s{m["seed"]}')
        record('TMC','Ma',m['fold'],m['seed'],100*m['source_accuracy'],m['source_ce'],p,weight_sha=m['weights'])
    # S53 exact source re-evaluation, including all failed seeds.
    path=ROOT/'research/s53_shen_tifs2022/analysis/S53_SOURCE_CONVERGENCE.csv';bind(path)
    for r in csv.DictReader(path.open(encoding='utf-8')):
        if r['method'] not in ('Ma-Spec-Siamese','Shen-CIS-CE','FAN-stage1','IB-RFF-stage2','WaveMLP-adapted'):continue
        p=Path(f'D:/crossatten/.execution-s53/runs/{r["method"]}__{r["seed"]}')
        result=read(p/'result.json');record('TIFS22',r['method'],0,int(r['seed']),float(r['validation_clean_accuracy_pct']),
            float(r['replayed_selection_ce']),p,weight_sha=result['sealed_sha256']['model.pt'])
    path=ROOT/'research/s55_wisig_hstem/audit/S55_HISTORICAL_TRAINING.csv';bind(path)
    for r in csv.DictReader(path.open(encoding='utf-8')):
        p=ROOT/r['historical_run'];m=read(p/'metrics.json');method=r['method']
        if method=='ASKNet':
            history=list(csv.DictReader((p/'history.csv').open(encoding='utf-8')))
            chosen=next(v for v in history if int(v['epoch'])==m['selected']['source_packet']['epoch'])
            acc=100*float(chosen['val_acc']);ce=float(chosen['val_ce']);h=m['weights_sha256']['model.pt']
        else:acc=100*m['source_val_acc'];ce=m['source_val_ce'];h=m.get('weights_sha256',{}).get('model.pt',m.get('checkpoint_sha256'))
        record(r['dataset'],method,int(r['fold']),int(r['seed']),acc,ce,p,weight_sha=h,
            scope='eligible only after final core adopts exactly the historical source split and target support; native recipe retained')
    write_csv(PUB/'BASELINE_REUSE_FITS.csv',rows)
    groups=[]
    for dataset,method in sorted({(r['dataset'],r['method']) for r in rows}):
        g=[r for r in rows if (r['dataset'],r['method'])==(dataset,method)];bad=[r['seed'] for r in g if not r['source_learning_verified']]
        groups.append(dict(dataset=dataset,method=method,fits=len(g),successful_source_fits=sum(r['source_learning_verified'] for r in g),
            reusable_checkpoints=sum(r['checkpoint_reusable'] for r in g),cohort_source_eligible=not bad,
            action='REUSE_NATIVE_COHORT_AFTER_PACKET_ALIGNMENT' if not bad else 'RETAIN_OLD_COHORT_AND_REPAIR_COMPLETE_METHOD_COHORT',
            failed_source_seeds=str(bad)))
    write_csv(PUB/'BASELINE_REUSE_COHORTS.csv',groups)
    ablations=[('Tokenizer depth2/3/4/5','research/s60_depth/evidence/S60BC_REGISTRATION.json','S60 B; await all18 seal'),
        ('A/A2 factorial','research/s60_depth/evidence/S60BC_REGISTRATION.json','S60 C; await all18 seal'),
        ('BN removal','21-hstem-mechanisms/decision.json','old A/TF32; mechanism reference, not exact A2 final cohort'),
        ('GELU removal','23-hstem-mechanism-evidence/registration.json','historical evidence; final recipe/component identity must match'),
        ('MHA depth0','13-mixer-cfo-mechanisms/decision_p1_source.json','old A; 0MHA available, 1/3MHA not established'),
        ('Mixer depth4','02-single-factor-screen/arms.json','HSTU, not PlainMHA or tokenizer depth'),
        ('token16/64','research/s60_depth/evidence/S60B_DEPTH_DESIGN.json','not tested in current S60; all output32'),
        ('physical component removal','research/s51_physics/results/S51_B_REGISTRATION.json','strategy screening differs from final TMC single-factor ablations'),
        ('equal two-view compute','research/s58_shen_a2/results/S58_COMPARISON.json','explicit same_training_compute=false; needs two-view AWGN control')]
    ar=[]
    for label,relative,verdict in ablations:
        p=ROOT/relative;bind(p);ar.append(dict(ablation=label,evidence=relative,available=p.exists(),reuse_verdict=verdict))
    write_csv(PUB/'ABLATION_REUSE.csv',ar)
    write(PUB/'REUSE_AUDIT.json',dict(status='SOURCE_AND_ARTIFACT_AUDITED',created_at=now(),fits=len(rows),cohorts=groups,
        target_score_used_for_eligibility=False,source_learning_gate='finite CE and clean source accuracy > chance + 5pp; a learning gate, not proof of optimal convergence',
        IQ_loaded=False,implementation_sources_preserved=True,files_sha256=bindings,
        important='WiSig legacy source split is adopted for final core to permit baseline reuse; S55 own weights are not automatically identical.'))
    text=['# 历史复现与复用资格','', '| 条目 | 方法 | 源学习通过fit | 总fit | 处置 |','|---|---|---:|---:|---|']
    for r in groups:text.append(f"| {r['dataset']} | {r['method']} | {r['successful_source_fits']} | {r['fits']} | {r['action']} |")
    text+=['','结构实现全部保留。源学习门槛不等于原论文数值复现或全局收敛证明；不读取目标得分决定保留哪些种子。',
        '整队列失败项保留；新修订完整重跑该方法队列，不将旧高分种子和新配方种子拼成三种子均值。',
        'checkpoint不存在或无法核对SHA时只允许复用已经审计的历史预测/表，不声称可直接重新推断；具体路径与SHA状态见逐fit清单。',
        'WiSig需先核对历史2023–2025包划分；不强制已成功基线重训7101–7103。']
    (HERE/'REUSE_AUDIT.zh-CN.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps(dict(fits=len(rows),cohorts=len(groups),all_source_eligible=sum(r['cohort_source_eligible'] for r in groups)),ensure_ascii=False))
    inventory()


def inventory():
    """Inventory configuration metadata across relevant historical studies."""
    import re
    dirs=['02-single-factor-screen','13-mixer-cfo-mechanisms','14-stem-mixer-attribution','15-hstem-attribution',
        '21-hstem-mechanisms','22-mechanism-closure','23-hstem-mechanism-evidence','26-long-patch-control','research']
    roots=[ROOT/d for d in dirs]
    for name,sub in [('s27-mechanism-identification','27-mechanism-identification'),('s27b-backend-interaction','27b-backend-interaction'),
        ('s28-affine-bn-gelu-audit','28-affine-bn-gelu-audit'),('s28ac-mechanism-training','28ac-mechanism-training')]:
        roots.append(Path('D:/crossatten/worktrees')/name/sub)
    fields=re.compile(r'(depth|token|patch_size|stem|gelu|batch.?norm|normalization|augmentation|recipe|tf32|epochs_budget|warmup)',re.I)
    files=[];rows=[]
    def visit(obj,path,result):
        if isinstance(obj,dict):
            for k,v in obj.items():
                if fields.search(k) and isinstance(v,(str,int,float,bool,list)):
                    val=json.dumps(v,ensure_ascii=False)
                    if len(val)<350:result.append((path+'.'+k,val))
                if k not in ('predictions','confusion','per_rx','per_TX','logits','counts'):visit(v,path+'.'+k,result)
        elif isinstance(obj,list):
            for i,v in enumerate(obj[:100]):
                if isinstance(v,dict):visit(v,path+f'[{i}]',result)
    for root in roots:
        if not root.exists():continue
        for p in root.rglob('*.json'):
            if p.is_relative_to(HERE) or any(part in ('fit_logs','results','analysis','output','__pycache__') for part in p.parts):continue
            if p.name not in ('config.json','arms.json') and not any(x in p.name.lower() for x in ('registration','decision','architecture','geometry')):continue
            if p.stat().st_size>3000000:continue
            try:value=read(p)
            except (ValueError,UnicodeError):continue
            items=[];visit(value,'$',items)
            if items:
                files.append(dict(path=str(p),sha256=digest(p)))
                for key,v in items:rows.append(dict(path=str(p),field=key,value=v,
                    qualification='metadata inventory only; exact model/data/recipe/precision/selection equivalence still required'))
    write_csv(PUB/'HISTORICAL_COMPONENT_INVENTORY.csv',rows)
    write(PUB/'HISTORICAL_COMPONENT_INVENTORY.json',dict(status='CONFIG_INVENTORY_COMPLETE',files=len(files),fields=len(rows),
        files_sha256=files,IQ_loaded=False,target_metrics_used_for_selection=False,
        note='S02 depth4 is HSTU; WiSig legacy3-stage is not LoRa4-stage. Inventory never automatically promotes a historical fit.'))
    print('Historical component inventory:',len(files),'metadata files,',len(rows),'fields',flush=True)


if __name__=='__main__':main()
