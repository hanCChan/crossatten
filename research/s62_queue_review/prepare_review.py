"""Record the requested hold and preserve the original proposal and deferred configurations."""
from qreview_common import *
import statistics


def main():
    runs=Path('D:/crossatten/.execution-s61/runs')
    if runs.exists() and any(runs.rglob('config.json')):raise PermissionError('S61 scientific fitting has started; inspect the active fit before amending scope')
    old_status=OLD/'STATUS.json';archive=PUB/'PRIOR_S61_STATUS.json'
    if old_status.exists() and not archive.exists():write(archive,read(old_status))
    hold=dict(status='QUEUE_REVIEW_REQUIRED',time=now(),authority='2026-12-06 user instruction: audit remaining budget and review S61 before formal fitting; defer MHA/token sensitivities',
        active_S60_continues_unchanged=True,S61_formal_fits_started=0,old_waiting_supervisor_stopped=True,
        approved_plan_required=str(DECISION),original_registration_retained=str(OLD/'evidence/CONVERGENCE_REGISTRATION_v2.json'))
    write(OLD/'evidence/S62_QUEUE_REVIEW_HOLD.json',hold)
    status=dict(phase='QUEUE_REVIEW_HOLD',time=now(),formal_training_started=False,review_scope='research/s62_queue_review')
    write(old_status,status);write(Path('D:/crossatten/.execution-s61/STATUS.json'),status)
    frozen=read(OLD/'evidence/CONVERGENCE_REGISTRATION_v2.json');source=read(ROOT/'research/s58_shen_a2/evidence/S58_REGISTRATION.json')
    units=[dict(fold=j['fold'],seed_label=j['seed_label'],seed=j['seed']) for j in source['jobs']]
    names=['MHA0','MHA1','MHA3','token16','token64']
    deferred={k:dict(status='DEFERRED_NOT_STARTED',delta=frozen['additional_main_variants'][k],fold_seed_units=units,
        epochs=200,updates_per_fit=25000,fits=6,prerequisite='separate explicit release after primary model and baseline tables') for k in names}
    write(PUB/'DEFERRED_CONFIGURATION_RECORDS.json',dict(original_registration_sha256=digest(OLD/'evidence/CONVERGENCE_REGISTRATION_v2.json'),
        sensitivity_fits=30,sensitivity_updates=750000,records=deferred,
        BN_GELU=dict(status='HISTORICAL_MECHANISM_EVIDENCE_FIRST',old_12fit_proposal_retained=True,new_exact_fit_auto_launch=False,
            reference='research/s61_convergence/evidence/ABLATION_REUSE.csv',limit='different training recipe/depth remains a historical mechanism reference, not a strict final-config ablation')))
    proof=EXEC/'SLEEP_EVENT_EVIDENCE.json'
    if proof.exists():
        raw=json.loads(proof.read_text(encoding='utf-8-sig'));fields=raw['fields']
        sleep=datetime.fromisoformat(fields['SleepTime'].replace('Z','+00:00'));wake=datetime.fromisoformat(fields['WakeTime'].replace('Z','+00:00'))
        summary=dict(cause='Windows S3 idle sleep, corroborated by Kernel-Power42 System Idle message and Power-Troubleshooter1 timestamps',
            sleep_local=sleep.astimezone(timezone(timedelta(hours=8))).isoformat(),wake_local=wake.astimezone(timezone(timedelta(hours=8))).isoformat(),
            sleep_seconds=(wake-sleep).total_seconds(),raw_event=raw,
            correction='Task-scoped AC-only SetThreadExecutionState request while existing S60 PID is alive; no permanent power-plan change',
            sleep_duration_field_note='Windows SleepDuration is transition telemetry, not total asleep interval; duration computed from SleepTime and WakeTime')
        write(PUB/'SLEEP_CAUSE_VERIFIED.json',summary)
    hashes={str(p):digest(p) for p in [ROOT/'research/s60_depth/study.py',ROOT/'research/s60_depth/evidence/S60BC_REGISTRATION.json',
        ROOT/'research/s60_external/external.py',ROOT/'research/s60_external/evidence/S60A_REGISTRATION.json',ROOT/'research/s60_execution/run.py',OLD/'evidence/CONVERGENCE_REGISTRATION_v2.json']}
    checked={}
    for registration in (ROOT/'research/s60_depth/evidence/S60BC_REGISTRATION.json',ROOT/'research/s60_external/evidence/S60A_REGISTRATION.json',OLD/'evidence/CONVERGENCE_REGISTRATION_v2.json'):
        bindings=read(registration)['code_sha256']
        for file,h in bindings.items():
            if digest(file)!=h:raise PermissionError('Frozen parent implementation changed: '+file)
        checked[str(registration)]=len(bindings)
    write(PUB/'FROZEN_PARENT_AUDIT.json',dict(status='PRESERVED',registered_code_files_checked=checked,parent_files_sha256=hashes,S60_precision_batch_epochs_seeds_changed=False,
        S61_old_source_changed=False,old_registrations_or_results_overwritten=False))
    timings=list(csv.DictReader((PUB/'HISTORICAL_TIMING_ANALYSIS.csv').open(encoding='utf-8')))
    loop=statistics.mean(float(r['measured_loop_mean_seconds']) for r in timings)
    bookkeeping=statistics.mean(float(r['mean_checkpoint_plus_bookkeeping_proxy_seconds']) for r in timings if r['mean_checkpoint_plus_bookkeeping_proxy_seconds'])
    isolated=PUB/'ISOLATED_PROFILE.json'
    write(PUB/'PERFORMANCE_FINDINGS.json',dict(time=now(),measured_completed_and_active_fit_logs=len(timings),
        mean_recorded_train_plus_validation_epoch_seconds=loop,mean_save_logging_bookkeeping_proxy_seconds=bookkeeping,
        augment_forward_backward_validate_separate_times_available=False,pure_checkpoint_time_available=False,
        attribution_limit='Only aggregate loop and coarse checkpoint/bookkeeping proxy are identifiable from old logs; separate stages require isolated profile.',
        active_math_preserving_changes=['removed non-core future jobs','task-scoped idle sleep prevention'],
        not_changed=['FP32/TF32','batch','number of epochs','validation frequency','checkpoint frequency','active formal training code'],
        isolated_profile_status=read(isolated)['status'] if isolated.exists() else 'PENDING_AFTER_S60',
        isolated_profile_sha256=digest(isolated) if isolated.exists() else None,
        isolated_profile='profile_after_s60.py, source-only, 210 bounded diagnostic updates, no target data, no reuse of diagnostic weights'))
    print('Review hold and sleep evidence recorded; all original registrations preserved',flush=True)


if __name__=='__main__':main()
