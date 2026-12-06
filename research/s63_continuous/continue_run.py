"""Honor continuous execution within the already presented reduced research scope."""
from pathlib import Path
import sys,os,subprocess,threading,traceback

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'research/s62_queue_review'))
import qreview_common as q

EXEC=Path('D:/crossatten/.execution-s63');PUB=HERE/'evidence'
AUTH=PUB/'CONTINUOUS_AUTHORIZATION.json'


def status(phase,**kw):
    value=dict(time=q.now(),phase=phase,**kw)
    q.write(EXEC/'STATUS.json',value);q.write(HERE/'STATUS.json',value)


def check_plan(expected,actual):
    # Timing is refreshed after S60; scientific scope and implementation may not expand.
    ignored={'time_basis_snapshot_sha256'}
    if {k:v for k,v in expected.items() if k not in ignored}!={k:v for k,v in actual.items() if k not in ignored}:
        raise PermissionError('The reduced scope or implementation changed; continuous authorization does not cover it')
    if set(actual['core_variants'])!={'no_CFO','no_phase','no_channel','two_view_AWGN'} or actual['core_ablation_fits']!=24:
        raise PermissionError('Only the four previously presented core controls are authorized')
    if actual['BN_GELU_auto_launch'] or actual['final_components_auto_launch'] or actual['deferred_sensitivity_fits']!=30:
        raise PermissionError('Sensitivity and component fits remain deferred')


def check_profile(directory):
    profile=q.read(directory/'ISOLATED_PROFILE.json')
    if profile.get('status')!='SOURCE_ONLY_PROFILE_COMPLETE' or profile.get('exact_profiled_update_matches_frozen_A2') is not True:
        raise PermissionError('Exact-math source profiling must pass before continuation')
    if profile.get('no_target_IQ') is not True or profile.get('formal_fits_started')!=0:
        raise PermissionError('The timing diagnostic must remain source-only and separate')
    for file,h in profile['files_sha256'].items():
        if q.digest(directory/file)!=h:raise PermissionError('Measured profile changed: '+file)
    return profile


def review_and_release():
    auth=q.read(AUTH);plan=q.read(q.PLAN)
    if auth['controller_sha256']!=q.digest(Path(__file__)):raise PermissionError('Authorized continuation controller changed')
    check_plan(auth['presented_reduced_plan'],plan)
    for file,h in plan['code_sha256'].items():
        if q.digest(file)!=h:raise PermissionError('Reviewed implementation changed: '+file)
    if q.digest(q.OLD/'evidence/CONVERGENCE_REGISTRATION_v2.json')!=plan['previous_S61_registration_sha256']:
        raise PermissionError('Frozen S61 parent changed')
    for phase in ('B','C'):
        if q.read(ROOT/f'research/s60_depth/results/{phase}/VERIFICATION.json')['status']!='PASS':
            raise PermissionError('S60 verification failed')
    check_profile(q.PUB)
    decision=dict(status='APPROVED',approved_plan_sha256=q.digest(q.PLAN),user_authority=auth['user_instruction'],
        authority_record_sha256=q.digest(AUTH),approval_mode='USER_AUTHORIZED_CONTINUATION_AFTER_UNCHANGED_SCOPE_AND_SOURCE_PROFILE_CHECKS',
        time=q.now(),measured_profile_sha256=q.digest(q.PUB/'ISOLATED_PROFILE.json'),
        automatic_scope_expansion=False,additional_MHA_token_BN_GELU_fits_authorized=False)
    if q.DECISION.exists() and q.read(q.DECISION).get('status') not in ('REVIEW_REQUIRED','APPROVED'):
        raise PermissionError('A subsequent review decision blocks continuation')
    if q.DECISION.exists() and q.read(q.DECISION).get('status')=='APPROVED':
        old=q.read(q.DECISION)
        if old.get('approved_plan_sha256')!=decision['approved_plan_sha256'] or old.get('authority_record_sha256')!=decision['authority_record_sha256']:
            raise PermissionError('Preserve an existing approval under different authority')
    else:q.write(q.DECISION,decision)
    q.require_review()


def awake():
    # Reuse the tested, task-scoped AC-only request without changing power plans or frozen code.
    import keep_awake
    keep_awake.EXEC=EXEC
    def run():
        try:keep_awake.main(os.getpid())
        except Exception:
            q.write(EXEC/'AWAKE_ERROR.json',dict(time=q.now(),traceback=traceback.format_exc()))
    threading.Thread(target=run,name='continuous-training-awake',daemon=True).start()


def main(wait_pid):
    EXEC.mkdir(parents=True,exist_ok=True)
    import msvcrt
    with (EXEC/'continuation.lock').open('a+b') as lock:
        if lock.seek(0,2)==0:lock.write(b'0');lock.flush()
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            awake();status('WAITING_FOR_S60_AND_SOURCE_AUDIT',wait_pid=wait_pid,continuous_reduced_queue_authorized=True)
            subprocess.run(['powershell','-NoProfile','-Command',f'Wait-Process -Id {int(wait_pid)} -ErrorAction SilentlyContinue'],creationflags=subprocess.CREATE_NO_WINDOW)
            if q.read(q.EXEC/'STATUS.json')['phase']!='QUEUE_REVIEW_REQUIRED':
                raise PermissionError('The source-only audit did not finish successfully')
            review_and_release()
            status('RUNNING_REDUCED_S61',core_controls=24,sensitivity_controls_started=0)
            import slim_runner
            # Publish the updated user authority before any formal S61 optimizer step.
            slim_runner.publish('Continue the reduced queue under explicit nonstop execution instruction')
            subprocess.run([sys.executable,'-u',str(q.HERE/'slim_runner.py')],cwd=ROOT,check=True)
            final=q.read(q.OLD/'STATUS.json')
            status(final['phase'],S61_status=final)
        except Exception as exc:
            status('STOPPED_ERROR_WITHOUT_SCOPE_EXPANSION',error=type(exc).__name__)
            q.write(HERE/'ERROR.json',dict(time=q.now(),traceback=traceback.format_exc()))
            raise


if __name__=='__main__':main(int(sys.argv[1]))
