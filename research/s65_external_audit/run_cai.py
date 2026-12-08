"""Native equalized validation followed by fixed w0 cohorts; no target tuning."""
from audit_common import *
import argparse
import traceback
import threading
import numpy as np
import torch
from cai_data import CAI_REG,NATIVE_MANIFEST,target
from cai_train import fit,verify,outputs
from cai_models import Student,materialize
from train import setup,statistics


def register():
    if CAI_REG.exists():
        return verify()
    check=read(EVIDENCE/'CAI_IMPLEMENTATION_CHECK.json')
    if check['status']!='PASS':
        raise PermissionError('Cai implementation checks required')
    for path,expected in check['code_sha256'].items():
        if digest(path)!=expected:
            raise PermissionError('Cai implementation differs from numerical checks')
    jobs=[dict(id='Cai-Domain-Invariant-nativeEQ_CaiNativeEqualized_f0_s300',dataset='CaiNativeEqualized',fold=0,seed=300,method='Cai-Domain-Invariant-nativeEQ',cohort='Cai-Domain-Invariant-nativeEQ_CaiNativeEqualized',per_receiver_batch=32,**{'lambda':.05,'beta':.01})]
    for dataset in ('ManyRx','ManySig'):
        for fold in range(4):
            for seed in (2023,2024,2025):
                jobs.append(dict(id=f'Cai-Domain-Invariant-w0_{dataset}_f{fold}_s{seed}',dataset=dataset,fold=fold,seed=seed,method='Cai-Domain-Invariant-w0',cohort='Cai-Domain-Invariant-w0_'+dataset,per_receiver_batch=32,**{'lambda':.05,'beta':.01}))
    if not NATIVE_MANIFEST.exists():
        raise PermissionError('Freeze native source packet roles before registration')
    paths=[HERE/name for name in ('cai_models.py','check_cai.py','cai_data.py','cai_train.py','run_cai.py','audit_common.py','data.py','train.py')]
    record=dict(status='FROZEN',time=now(),authority_sha256=digest(AUTHORITY),paper_path=check['paper_path'],paper_sha256=check['paper_sha256'],implementation_check_sha256=digest(EVIDENCE/'CAI_IMPLEMENTATION_CHECK.json'),jobs=jobs,maximum_fits=25,stages_per_fit=2,teacher_epochs=100,student_epochs=100,teacher_batch=32,student_batch='32 per registered source RX, balanced cyclic source permutations',teacher_optimizer='PyTorch Adam lr0.001 weight_decay0',student_optimizer='PyTorch Adam lr0.001 weight_decay0',teacher_representation='angle(FFT256(I+jQ)); no FFT shift',student_features='512 split256/256; teacher features256; same complex convolutions and active3convolution forward as official',selection='teacher:last maximum source validation accuracy; student:earliest strict maximum source validation accuracy; both full100epochs',objective='paper Eq5 CE+0.05*MSE(F1,teacher)+0.01*mean pairwise CORAL(F2)',hyperparameters='official CLI defaults fixed before target evaluation; no target-driven grid',native_proxy='ManySig equalized, first capture day, archive-order RX1..6 source and RX7..12 target;200packet/TX/RX;80/20 per-source split random_state32; packet realization reconstructed and explicitly not guaranteed identical to paper',adapted_protocol='unchanged historical w0 non-equalized unit-power IQ256, fixed original folds/seeds and packet IDs; native equalized results never mixed into w0 table',native_source_gate='teacher and student clean source validation>=80%, minimum class recall>=50%, source training>=90%; target/published score difference never selects hyperparameters or seeds',inactive_parameters='retain unused original conv4; report total and active parameter count separately',code_sha256={str(path):digest(path) for path in paths},frozen_HStem_config_sha256=digest(FINAL_CONFIG),source_alignment_sha256=digest(ROOT/'research/s61_convergence/evidence/WISIG_ALIGNED_SPLITS.json'),original_data_freeze_sha256=digest(ROOT/'research/s55_wisig_hstem/evidence/S55_DATA_FREEZE.json'),protected_RX_access=False)
    record['native_source_manifest_sha256']=digest(NATIVE_MANIFEST)
    record['sampler_difference']='official contiguous deterministic per-RX batches replaced by per-epoch source-only permutations; unequal benchmark domains use cyclic wrap, never remove RX cells'
    immutable(CAI_REG,record)
    print('Registered25 Cai fits, each teacher100 + student100; no source optimization yet',flush=True)
    return record


def evaluate(cohort):
    jobs=[job for job in verify()['jobs'] if job['cohort']==cohort]
    results=[]
    for job in jobs:
        result=read(RUNS/job['id']/'result.json')
        if result['registration_sha256']!=digest(CAI_REG):
            raise ValueError('Cai source scope differs')
        for name,expected in result['sealed_sha256'].items():
            if digest(RUNS/job['id']/name)!=expected:
                raise ValueError('Cai sealed checkpoint changed')
        results.append(result)
    seal=EVIDENCE/'seals'/(cohort+'.json')
    immutable(seal,dict(status='ALL_COMPLETE',cohort=cohort,registration_sha256=digest(CAI_REG),jobs=[job['id'] for job in jobs],result_sha256={job['id']:digest(RUNS/job['id']/'result.json') for job in jobs}))
    folder=RESULTS/'predictions'/cohort
    folder.mkdir(parents=True,exist_ok=True)
    marker=folder/'COMPLETE.json'
    if marker.exists():
        for name,expected in read(marker)['files_sha256'].items():
            if digest(folder/name)!=expected:
                raise ValueError('Cai historical target results changed')
        return
    rows=[]
    for job,result in zip(jobs,results):
        setup(job['seed'])
        classes=10 if job['dataset']=='ManyRx' else 6
        model=materialize(Student(classes),device='cuda').eval()
        model.load_state_dict(torch.load(RUNS/job['id']/'model.pt',map_location='cpu',weights_only=True))
        raw=target(job,seal)
        for task,block in raw.items():
            probabilities=[]
            with torch.inference_mode():
                for values in np.array_split(block['x'],max(1,(len(block['x'])+255)//256)):
                    _,score=model(torch.from_numpy(np.ascontiguousarray(values)).cuda())
                    probabilities.append(score.softmax(1).cpu().numpy())
            probability=np.concatenate(probabilities)
            prediction=probability.argmax(1)
            name=job['id']+'_'+task+'.npz'
            np.savez_compressed(folder/name,probabilities=probability,pred=prediction,y=block['y'],ids=block['ids'],rx=block['rx'])
            for rx in np.unique(block['rx']):
                use=block['rx']==rx
                rows.append(dict(dataset=job['dataset'],direction='',method=job['method'],fold=job['fold'],seed=job['seed'],task=task,rx=int(rx),packets=int(use.sum()),job_id=job['id'],source_diagnostic_pass=result['G3_diagnostic_pass'],prediction_file=name,**statistics(block['y'][use],prediction[use],classes)))
        del raw,model
        torch.cuda.empty_cache()
    write_csv(folder/'PER_RX_METRICS.csv',rows)
    immutable(marker,dict(status='COMPLETE',all_source_seeds_sealed=True,native_equalized=jobs[0]['dataset']=='CaiNativeEqualized',target_selection=False,registration_sha256=digest(CAI_REG),files_sha256={path.name:digest(path) for path in folder.iterdir() if path.suffix in ('.csv','.npz')}))
    if jobs[0]['dataset']=='CaiNativeEqualized':
        actual=float(np.mean([row['accuracy_pct'] for row in rows]))
        write(EVIDENCE/'CAI_NATIVE_REPRODUCTION.json',dict(status='REPRESENTATIVE_NATIVE_RECONSTRUCTION_COMPLETE',time=now(),published_R6_6_accuracy_pct=92.5,reproduced_RX_equal_accuracy_pct=actual,difference_pp=actual-92.5,diagnostic_reference='2..3pp discrepancy is an investigation cue, not a target-score-based model acceptance filter',exact_author_RX_and_packet_mapping_proven=False,equalized=True,source_fit_qualified=results[0]['G3_diagnostic_pass'],native_weight_seal_sha256=digest(seal),source_hyperparameters_frozen=True,benchmark_hyperparameters_unchanged=True,limitation='native source/target conditions reconstructed from paper+code; authors exact physicalRX mapping and packet draw not released; no claim of exact original score replication'))
    print(now(),'CAI_TARGET_COMPLETE',cohort,len(rows),'RX rows',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--register-only',action='store_true')
    args=parser.parse_args()
    registration=register()
    if args.register_only:
        return
    import msvcrt
    with (EXEC/'cai_queue.lock').open('a+b') as lock:
        if lock.seek(0,2)==0:
            lock.write(b'0')
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        sys.path.insert(0,str(ROOT/'research/s62_queue_review'))
        import keep_awake
        keep_awake.EXEC=EXEC/'cai_keep_awake'
        threading.Thread(target=keep_awake.main,args=(os.getpid(),),daemon=True).start()
        failed=[]
        native=registration['jobs'][0]
        write(EXEC/'CAI_STATUS.json',dict(time=now(),phase='CAI_SOURCE_STARTING',pid=os.getpid(),job_id=native['id']))
        try:
            result=fit(native)
            if not result['G3_diagnostic_pass']:
                write(EXEC/'CAI_STATUS.json',dict(time=now(),phase='CAI_NATIVE_SOURCE_REVIEW_REQUIRED',pid=os.getpid(),native_result_sha256=digest(RUNS/native['id']/'result.json'),adapted_fits_not_started=True))
                return
            evaluate(native['cohort'])
        except Exception:
            write(EXEC/'cai_failures/native.json',dict(time=now(),traceback=traceback.format_exc()))
            write(EXEC/'CAI_STATUS.json',dict(time=now(),phase='CAI_NATIVE_STOPPED_RESUMABLE',pid=os.getpid(),adapted_fits_not_started=True))
            raise
        for job in registration['jobs'][1:]:
            try:
                fit(job)
            except Exception:
                failure=dict(time=now(),job=job,traceback=traceback.format_exc())
                failed.append(job['id'])
                write(EXEC/'cai_failures'/(job['id']+'.json'),failure)
                print('CAI_FIT_FAILED',job['id'],failure['traceback'],flush=True)
            finally:
                torch.cuda.empty_cache()
            cohort_jobs=[candidate for candidate in registration['jobs'] if candidate['cohort']==job['cohort']]
            if job==cohort_jobs[-1] and all((RUNS/candidate['id']/'result.json').exists() for candidate in cohort_jobs):
                try:
                    evaluate(job['cohort'])
                except Exception:
                    failure=dict(time=now(),cohort=job['cohort'],traceback=traceback.format_exc())
                    failed.append(job['cohort'])
                    write(EXEC/'cai_failures'/(job['cohort']+'_evaluation.json'),failure)
                    print('CAI_EVALUATION_FAILED',failure['traceback'],flush=True)
        write(EXEC/'CAI_STATUS.json',dict(time=now(),phase='CAI_QUEUE_FINISHED_ACCEPTANCE_SEPARATE',pid=os.getpid(),completed=sum((RUNS/job['id']/'result.json').exists() for job in registration['jobs']),registered=25,failed=failed,scientific_acceptance_complete=False))


if __name__=='__main__':
    main()
