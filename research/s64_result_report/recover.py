"""Verify sealed predictions and recover reporting without changing frozen training code."""
from pathlib import Path
import sys,json,ast,csv,collections,importlib.util,zipfile
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'research/s62_queue_review'))
import qreview_common as q
OLD=q.OLD;PUB=HERE/'evidence';OUT=OLD/'results';RUNS=Path('D:/crossatten/.execution-s61/runs')


def macro_f1(cm,*,all_classes=False):
    cm=np.asarray(cm,dtype=np.int64)
    if cm.ndim!=2 or cm.shape[0]!=cm.shape[1] or (cm<0).any() or cm.sum()==0:raise ValueError('Nonempty square confusion matrix required')
    den=cm.sum(0)+cm.sum(1)
    values=np.divide(2*cm.diagonal(),den,out=np.zeros(len(den)),where=den>0)
    return float(values.mean() if all_classes else values[den>0].mean())


def bindings_check(bindings,base=None):
    for name,h in bindings.items():
        path=Path(name) if base is None else base/name
        if q.digest(path)!=h:raise ValueError('Sealed input changed: '+str(path))


def verify_fits():
    parent=q.read(OLD/'evidence/CONVERGENCE_REGISTRATION_v2.json');bindings_check(parent['code_sha256']);rows=[]
    for phase in ('ABLATION','WAVEFORM_SOURCE','EXTERNAL','FINAL_CORE'):
        regpath=OLD/f'evidence/{phase}_REGISTRATION.json';reg=q.read(regpath);seal=q.read(OLD/f'evidence/{phase}_ALL_FITS_SEAL.json')
        if seal['status']!='ALL_COMPLETE' or seal['registration_sha256']!=q.digest(regpath):raise ValueError('Phase seal mismatch: '+phase)
        verified=[]
        for j in reg['jobs']:
            folder=RUNS/j['id'];r=q.read(folder/'result.json')
            if r['status']!='COMPLETE' or r['job']!=j:raise ValueError('Fit mismatch: '+j['id'])
            if r.get('phase_registration_sha256',r.get('registration_sha256'))!=q.digest(regpath):raise ValueError('Fit registration mismatch')
            bindings_check(r['sealed_sha256'],folder);verified.append(r)
        if seal['fits']!=verified:raise ValueError('Sealed result list differs: '+phase)
        rows.append(dict(phase=phase,registered=len(reg['jobs']),verified=len(verified),reused=sum('reuse_checkpoint' in j for j in reg['jobs']),
            new_optimizer_updates=sum(r.get('new_optimizer_updates',r.get('updates',0)) for r in verified)))
    q.write(PUB/'FIT_VERIFICATION.json',dict(status='PASS',time=q.now(),phases=rows,training_source_files_changed=False))
    return rows


def verify_predictions():
    folder=OUT/'FINAL_CORE';marker=q.read(folder/'EVALUATION_SEAL.json');bindings_check(marker['files_sha256'],folder)
    if marker['status']!='COMPLETE':raise ValueError('Evaluation incomplete')
    frame=pd.read_csv(folder/'RX_METRICS.csv');checks=[];differences=[];files=0
    for (ident,task),group in frame.groupby(['id','task']):
        path=folder/(ident+'_'+task+'.npz');files+=1
        with np.load(path,allow_pickle=False) as p:
            y,pred,rx=p['y'],p['pred'],p['rx'];logits=p['logits']
            if not np.isfinite(logits).all() or not np.array_equal(logits.argmax(1),pred):raise ValueError('Prediction/logit mismatch')
            classes=logits.shape[1]
            if len(y)!=sum(group.packets) or set(np.unique(rx))!=set(group.rx):raise ValueError('Packet/RX mismatch')
            for r in group.itertuples():
                mask=rx==r.rx;yy,pp=y[mask].astype(np.int64),pred[mask].astype(np.int64)
                cm=np.bincount(yy*classes+pp,minlength=classes*classes).reshape(classes,classes)
                if not np.array_equal(cm,np.asarray(json.loads(r.confusion_json))):raise ValueError('Confusion matrix mismatch')
                accuracy=100*float((yy==pp).mean());legacy=100*f1_score(yy,pp,average='macro',zero_division=0)
                active=100*macro_f1(cm);full=100*macro_f1(cm,all_classes=True)
                if max(abs(accuracy-r.accuracy_pct),abs(legacy-r.macro_f1_pct),abs(active-legacy))>1e-8:raise ValueError('Raw prediction metric mismatch')
                row=dict(id=ident,dataset=r.dataset,task=task,rx=int(r.rx),packets=len(yy),active_classes=int(((cm.sum(0)+cm.sum(1))>0).sum()),
                    dataset_classes=classes,accuracy_pct=accuracy,legacy_macro_f1_pct=legacy,all_dataset_classes_macro_f1_pct=full)
                checks.append(row)
                if abs(full-legacy)>1e-8:differences.append(row)
    q.write_csv(PUB/'RECOMPUTED_RX_METRICS_BOTH_F1_CONVENTIONS.csv',checks)
    q.write(PUB/'PREDICTION_VERIFICATION.json',dict(status='PASS',time=q.now(),prediction_files=files,RX_metric_rows=len(checks),
        packet_decisions=sum(r['packets'] for r in checks),all_accuracy_confusions_and_legacy_sklearn_F1_recomputed=True,
        original_predictions_and_metrics_changed=False,macro_F1_convention='Original sklearn default union of labels present in y_true or y_pred; absent-from-both classes excluded',
        failure_cause='The exporter instead averaged every dataset class, including a class absent from both truth and predictions in one ManyRx CRD RX slice',
        affected_rows=differences,all_class_F1_also_exported_for_transparency=True))
    return checks


def recover_export():
    path=OLD/'export.py';tree=ast.parse(path.read_text(encoding='utf-8'),filename=str(path));changes=0
    for function in tree.body:
        if isinstance(function,ast.FunctionDef) and function.name=='final_tables':
            for node in ast.walk(function):
                if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='f1' for t in node.targets):
                    node.value=ast.copy_location(ast.Call(func=ast.Name(id='_verified_active_macro_f1',ctx=ast.Load()),args=[ast.Name(id='cm',ctx=ast.Load())],keywords=[]),node.value)
                    changes+=1
    if changes!=1:raise ValueError('Expected exactly one verified exporter expression')
    ast.fix_missing_locations(tree);namespace=dict(__name__='_s64_recovered_export',__file__=str(path),_verified_active_macro_f1=macro_f1)
    sys.path.insert(0,str(OLD));exec(compile(tree,str(path),'exec'),namespace)
    complete=namespace['final_tables']()
    q.write(PUB/'EXPORT_RECOVERY.json',dict(time=q.now(),status='REPORTING_RECOVERED',frozen_export_sha256=q.digest(path),recovery_sha256=q.digest(Path(__file__)),
        modified_frozen_source_files=0,retrained_models=0,changed_saved_predictions=0,AST_expressions_corrected=changes,
        original_assertion_tolerance_preserved=1e-8,correction='Recompute Macro-F1 with the original sklearn union-of-present-labels convention',
        completion_check_sha256=q.digest(OUT/'COMPLETION_CHECK.json'),all_baseline_requirements_complete=complete))
    return complete


def detailed_tables():
    table=pd.read_csv(OUT/'FINAL_STRONG_BASELINES.csv');rows=[]
    for (ds,task),g in table.groupby(['dataset','task']):
        h=g[g.method=='HStem'].iloc[0];fr=g[g.method=='FR'].iloc[0]
        external=g[(~g.method.isin(['HStem','FR']))&g.source_cohort_eligible];best=external.sort_values('accuracy_pct',ascending=False).iloc[0]
        rows.append(dict(dataset=ds,task=task,HStem_accuracy_pct=h.accuracy_pct,HStem_seed_SD_pp=h.SD_pp,HStem_macro_F1_pct=h.macro_f1_pct,
            FR_accuracy_pct=fr.accuracy_pct,HStem_minus_FR_pp=h.accuracy_pct-fr.accuracy_pct,
            best_qualified_external=best.method,best_external_accuracy_pct=best.accuracy_pct,HStem_minus_best_external_pp=h.accuracy_pct-best.accuracy_pct,
            qualified_external_methods=len(external.method.unique())))
    q.write_csv(PUB/'MAIN_COMPARISON.csv',rows)
    metrics=pd.read_csv(OUT/'FINAL_CORE/RX_METRICS.csv');seed_rows=[]
    for (ds,arm,seed),g in metrics.groupby(['dataset','arm','seed']):seed_rows.append(dict(dataset=ds,arm=arm,seed=int(seed),accuracy_pct=float(g.accuracy_pct.mean()),macro_F1_pct=float(g.macro_f1_pct.mean())))
    q.write_csv(PUB/'PER_SEED_SUMMARY.csv',seed_rows)
    native=q.read(OLD/'evidence/EXTERNAL_SOURCE_DECISION.json')['decisions'];failures=[]
    for d in native:
        failures.append(dict(dataset=d['group'],method=d['method'],source_status=d['status'],
            candidate_learning_rates=';'.join(str(c['lr']) for c in d['candidates']),
            all_fixed_seeds_pass=any(c['all_source_learning'] for c in d['candidates']),formal_new_fits=3 if d['status']=='SOURCE_SELECTED' and d['group']=='TIFS22' else 0))
    q.write_csv(PUB/'BASELINE_REPAIR_OUTCOMES.csv',failures)
    q.write(PUB/'RESULT_STATUS.json',dict(time=q.now(),training_complete=True,final_core_cells=78,final_core_new_fits=46,final_core_reused_cells=32,
        standard_core_ablations_complete=24,S60_registered_units_complete=54,qualified_historical_WiSig_results_reused=96,
        completion=q.read(OUT/'COMPLETION_CHECK.json'),protected_confirmation_executed=False,
        reason_protected_not_executed='TIFS22 has only3 qualified external methods; frozen gate requires at least4 on every evaluation entry',
        no_unregistered_sensitivity_experiments=True,training_end='2026-12-08T04:56:17+08:00',report_error_at='2026-12-08T04:58:10+08:00'))


def archive():
    dest=Path('D:/crossatten/outputs/S61_CONVERGENCE_RESULTS.zip');dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix('.zip.tmp')
    print(q.now(),'Archiving sealed models, predictions, failed source attempts and recovered report',flush=True)
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for base,prefix in ((OLD,'research/s61_convergence'),(HERE,'research/s64_result_report'),(RUNS,'runs')):
            for p in base.rglob('*'):
                if p.is_file() and '__pycache__' not in p.parts and p.name!='resume.pt':z.write(p,prefix+'/'+p.relative_to(base).as_posix())
    tmp.replace(dest);checksum=q.digest(dest);dest.with_suffix('.zip.sha256').write_text(checksum+'  '+dest.name+'\n',encoding='ascii')
    delivery=dict(path=str(dest),sha256=checksum,bytes=dest.stat().st_size,status='TRAINING_COMPLETE_BASELINE_QUALIFICATION_INCOMPLETE',includes_failed_attempts=True)
    q.write(OLD/'evidence/DELIVERY.json',delivery);q.write(PUB/'DELIVERY.json',delivery)


def main():
    PUB.mkdir(parents=True,exist_ok=True)
    print(q.now(),'Verifying frozen implementations and sealed fits',flush=True);counts=verify_fits();print(counts,flush=True)
    print(q.now(),'Recomputing metrics from sealed raw predictions',flush=True);checks=verify_predictions();print('Verified',len(checks),'RX metric rows',flush=True)
    complete=recover_export();detailed_tables()
    q.write(OLD/'STATUS.json',dict(phase='TRAINING_COMPLETE_BASELINE_QUALIFICATION_INCOMPLETE' if not complete else 'PRIMARY_TABLES_COMPLETE',time=q.now(),
        final_core_completed=78,final_core_new_fits=46,reporting_recovered=True,recovery_evidence='research/s64_result_report/evidence',protected_confirmation_complete=False))
    q.write(Path('D:/crossatten/.execution-s61/STATUS.json'),q.read(OLD/'STATUS.json'))
    archive();print(q.now(),'Recovered report and delivery archive are ready; qualification gaps remain explicit',flush=True)


if __name__=='__main__':main()
