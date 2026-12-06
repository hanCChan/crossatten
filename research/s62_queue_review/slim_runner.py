"""Explicit reviewed scope adapter; original S61 files and registrations remain frozen."""
from qreview_common import *
import sys,copy,contextlib,subprocess,time,traceback,importlib.util


def reviewed_scope(c,e):
    decision=require_review();plan=read(PLAN)
    if not (PUB/'ISOLATED_PROFILE.json').exists() or read(PUB/'ISOLATED_PROFILE.json').get('status')!='SOURCE_ONLY_PROFILE_COMPLETE':raise PermissionError('Isolated profile and concrete queue review must precede S61 fitting')
    for file,h in plan['code_sha256'].items():
        if digest(file)!=h:raise PermissionError('Reviewed adapter implementation changed: '+file)
    if digest(OLD/'evidence/CONVERGENCE_REGISTRATION_v2.json')!=plan['previous_S61_registration_sha256']:raise PermissionError('Frozen parent changed')
    original_variants=c.VARIANTS;original_components=c.final_components;original_freeze=e.freeze
    selected={k:copy.deepcopy(original_variants[k]) for k in plan['core_variants']}
    amendment=dict(status='USER_REVIEW_APPROVED',approved_plan_sha256=digest(PLAN),decision_sha256=digest(DECISION),
        frozen_parent_sha256=plan['previous_S61_registration_sha256'],selected_variants=selected,deferred=plan['deferred_sensitivity'],
        historical_BN_GELU_evidence_first=True,no_automatic_component_fit=True,adapter_sha256=digest(Path(__file__)))
    authority=PUB/'APPROVED_SCOPE_AMENDMENT.json'
    if authority.exists():
        if read(authority)!=amendment:raise PermissionError('Keep existing approved scope amendment')
    else:write(authority,amendment)
    def components(frozen):
        write(PUB/'BN_GELU_OPTIONAL_AFTER_MAIN.json',dict(status='NOT_SCHEDULED',final_recipe=frozen['config']['augmentation'],
            reason='Historical mechanism evidence is retained; exact final-configuration gaps require a separate explicit decision after primary tables.'))
    def freeze(phase,jobs):
        path=c.PUB/(phase+'_REGISTRATION.json');existed=path.exists()
        p=original_freeze(phase,jobs)
        if existed:
            if p.get('scope_amendment_sha256')!=digest(authority):raise PermissionError('Existing phase belongs to a different scope; do not overwrite')
        else:
            p.update(scope_amendment_sha256=digest(authority),reviewed_adapter_sha256=digest(Path(__file__)),
                deferred_variants=plan['deferred_sensitivity'],BN_GELU_auto_launch=False)
            write(path,p)  # First registration is augmented before the first optimizer step.
        return p
    c.VARIANTS=selected;c.final_components=components;e.freeze=freeze
    @contextlib.contextmanager
    def active():
        try:yield
        finally:c.VARIANTS=original_variants;c.final_components=original_components;e.freeze=original_freeze
    return active()


def main():
    require_review()  # Fail before importing GPU/data modules if approval is missing.
    sys.path.insert(0,str(OLD))
    import converge as c,engine as e
    loader=importlib.util.spec_from_file_location('_s62_frozen_original_runner',OLD/'run.py')
    original=importlib.util.module_from_spec(loader);loader.loader.exec_module(original)
    import msvcrt
    try:
        with (Path('D:/crossatten/.execution-s61')/'runner.lock').open('r+b') as own,Path('D:/crossatten/.execution-s60/queue.lock').open('r+b') as gpu:
            for f in (own,gpu):f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            with reviewed_scope(c,e):
                # Direct calls retain the reviewed scope in memory; launching the old
                # unadapted subprocess dispatcher would incorrectly restore all11 arms.
                original.status('REVIEWED_CORE_ABLATIONS');c.run_ablations();publish('Report reviewed four-arm physical and compute controls')
                original.status('SOURCE_ONLY_WAVEFORM_RECIPE');c.waveform_screen()
                write(PUB/'FINAL_MODEL_SCOPE_LINEAGE.json',dict(final_config_sha256=digest(c.FINAL),reviewed_scope_sha256=digest(PUB/'APPROVED_SCOPE_AMENDMENT.json')))
                publish('Freeze final model under the reduced reviewed scope')
                import external_baselines
                original.status('BASELINE_REPAIR_AND_COMPLETION');external_baselines.run();publish('Complete applicable external baseline cohorts')
                original.status('FIVE_ENTRY_FINAL_CORE');c.run_final()
                import export
                export.efficiency();complete=export.final_tables();publish('Report final five-entry primary comparisons before optional sensitivities')
                if not complete:original.status('INCOMPLETE_BASELINE_QUALIFICATION');original.archive();return
                import confirm
                original.status('POST_FREEZE_PROTECTED_CONFIRMATION');confirm.run();original.archive()
                original.status('COMPLETE_REVIEWED_SCOPE');publish('Archive reviewed primary results and frozen independent confirmation')
    except Exception as exc:
        write(HERE/'SLIM_RUN_ERROR.json',dict(time=now(),exception=type(exc).__name__,traceback=traceback.format_exc()));raise


def publish(message):
    scopes=['research/s61_convergence','research/s62_queue_review']
    subprocess.run(['git','add','--',*scopes],cwd=ROOT,check=True)
    code=subprocess.run(['git','diff','--cached','--quiet','--',*scopes],cwd=ROOT).returncode
    if code==1:subprocess.run(['git','commit','-m',message,'--',*scopes],cwd=ROOT,check=True)
    elif code:raise RuntimeError('git diff failed')
    for attempt in range(3):
        r=subprocess.run(['git','-c','http.version=HTTP/1.1','-c','http.lowSpeedTime=30','-c','http.lowSpeedLimit=1024','push','origin','HEAD:writing/tifs-hstem-submission'],cwd=ROOT)
        if r.returncode==0:return
        time.sleep(3)
    raise RuntimeError('Scientific results committed locally; remote push could not complete')


if __name__=='__main__':main()
