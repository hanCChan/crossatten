"""Wait for local workers, finish fixed evaluation, archive and push this task only.

An execution snapshot is explicitly not a declaration of scientific acceptance.
"""
from audit_common import *
import argparse
import hashlib
import subprocess
import time
import zipfile
import ctypes


def running(pid):
    if not pid:
        return False
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.restype=ctypes.c_void_p
    kernel.OpenProcess.argtypes=[ctypes.c_uint32,ctypes.c_int,ctypes.c_uint32]
    kernel.GetExitCodeProcess.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_uint32)]
    kernel.CloseHandle.argtypes=[ctypes.c_void_p]
    handle=kernel.OpenProcess(0x1000,False,int(pid))
    if not handle:
        return False
    try:
        code=ctypes.c_uint32()
        return bool(kernel.GetExitCodeProcess(handle,ctypes.byref(code)) and code.value==259)
    finally:
        kernel.CloseHandle(handle)


def command(script,*arguments):
    return subprocess.run([sys.executable,'-u',str(HERE/script),*arguments],cwd=ROOT,check=True)


def archive_parts(paths, output, manifest, limit_bytes=1500*1024*1024):
    """Independently extractable ZIPs below the release per-asset size limit."""
    groups, current, size = [], [], 0
    for name,path in sorted(paths.items()):
        length=path.stat().st_size
        if length>limit_bytes:
            raise ValueError('Single artifact exceeds the archive part budget: '+name)
        if current and size+length>limit_bytes:
            groups.append(current)
            current,size=[],0
        current.append((name,path))
        size+=length
    if current:groups.append(current)
    records=[]
    for index,group in enumerate(groups,1):
        temporary=output/f's65plus_snapshot_part{index:03d}.zip'
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as target:
            target.write(manifest,'FILES.json')
            for name,path in group:target.write(path,name)
        checksum=digest(temporary)
        path=output/f's65plus_execution_{checksum[:12]}_part{index:03d}.zip'
        if path.exists():
            if digest(path)!=checksum:raise ValueError('Archive identity collision')
            temporary.unlink()
        else:temporary.replace(path)
        records.append(dict(part=index,path=str(path),sha256=checksum,bytes=path.stat().st_size,files=len(group)))
    return records


def archive():
    paths={}
    for path in HERE.rglob('*'):
        if path.is_file() and path.name!='EXECUTION_ARCHIVE.json' and '__pycache__' not in path.parts and path.suffix not in ('.pyc','.tmp'):
            paths[path.relative_to(ROOT).as_posix()]=path
    for folder in RUNS.iterdir():
        if not folder.is_dir():
            continue
        for stage in (folder,folder/'teacher',folder/'student'):
            for name in ('model.pt','result.json','history.csv','config.json','source_predictions.npz'):
                path=stage/name
                if path.is_file():
                    paths['execution/runs/'+path.relative_to(RUNS).as_posix()]=path
        for path in folder.glob('stage_*.pt'):
            paths['execution/runs/'+path.relative_to(RUNS).as_posix()]=path
    for path in EXEC.glob('*.log'):
        paths['execution/logs/'+path.name]=path
    for path in (EXEC/'v1_startup_failures').glob('*.json'):
        paths['execution/startup_failures/'+path.name]=path
    for historical_review in (EVIDENCE/'HISTORICAL_WIFI_REUSE_REVIEW_v3.json',EVIDENCE/'HISTORICAL_LORA_REUSE_REVIEW_v3.json'):
        for entry in read(historical_review)['archive_files'] if historical_review.exists() else []:
            path=Path(entry['path'])
            if digest(path)!=entry['sha256']:
                raise ValueError('Reviewed historical artifact changed before archival')
            paths['historical_records/'+entry['relative_path']]=path
    for folder in (EXEC/'source_probes').glob('*'):
        for name in ('model.pt','config.json','history.csv','source_predictions.npz','COMPLETE.json'):
            path=folder/name
            if path.is_file():
                paths['execution/source_probes/'+folder.name+'/'+name]=path
    upstream_manifest=EVIDENCE/'UPSTREAM_FILES.json'
    if upstream_manifest.exists():
        for entry in read(upstream_manifest)['files']:
            path=Path(entry['path'])
            if digest(path)!=entry['sha256']:
                raise ValueError('Recorded upstream source changed before archival')
            paths['upstream_code/'+entry['paper_id']+'/'+entry['relative_path']]=path
        from registry import PAPERS
        for paper,_,_,_,_,root in PAPERS:
            if root:
                for name in ('LICENSE','LICENSE.md','LICENSE.txt','COPYING'):
                    if (root/name).is_file():
                        paths['upstream_code/'+paper+'/'+name]=root/name
    for name in ('failures','ma_failures','cai_failures','wifi_failures','lora_supplement_failures'):
        for path in (EXEC/name).glob('*.json'):
            paths['execution/'+name+'/'+path.name]=path
    for name in ('ACCESS.jsonl','STATUS.json','MA_STATUS.json','CAI_STATUS.json','FCN_PROBE_STATUS.json','WIFI_STATUS.json','LORA_SUPPLEMENT_STATUS.json'):
        if (EXEC/name).is_file():
            paths['execution/'+name]=EXEC/name
    inventory=[dict(archive_path=name,bytes=path.stat().st_size,sha256=digest(path)) for name,path in sorted(paths.items())]
    output=EXEC/'archive'
    output.mkdir(exist_ok=True)
    manifest=output/'FILES.json'
    write(manifest,dict(time=now(),files=inventory,raw_IQ_included=False,optimizer_recovery_states_included=False,qualified_completion=read(RESULTS/'EXTERNAL_COMPLETION_CHECK.json')['status']))
    parts=archive_parts(paths,output,manifest)
    write(EVIDENCE/'EXECUTION_ARCHIVE.json',dict(status='LOCAL_BYTE_EXACT_ARCHIVE_CREATED',time=now(),parts=parts,
          bytes=sum(part['bytes'] for part in parts),files=len(paths),raw_IQ_included=False,
          independently_extractable_parts=True,scientific_acceptance=read(RESULTS/'EXTERNAL_COMPLETION_CHECK.json')['status']))
    return [Path(part['path']) for part in parts]


def push():
    expected='exp/s65-final-experiment-acceptance'
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    if branch!=expected:
        write(EVIDENCE/'GITHUB_PUSH_STATUS.json',dict(status='PENDING_BRANCH_CHANGED',expected=expected,current=branch))
        return
    staged=subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines()
    if any(not path.startswith('research/s65_external_audit/') and path!='.gitattributes' for path in staged):
        write(EVIDENCE/'GITHUB_PUSH_STATUS.json',dict(status='PENDING_UNRELATED_STAGED_FILES'))
        return
    subprocess.run(['git','add','--','research/s65_external_audit'],cwd=ROOT,check=True)
    if subprocess.run(['git','diff','--cached','--quiet'],cwd=ROOT).returncode:
        subprocess.run(['git','commit','-m','Archive completed S65+ execution evidence with explicit acceptance gaps'],cwd=ROOT,check=True)
    result=subprocess.run(['git','push','origin','HEAD:refs/heads/'+expected],cwd=ROOT,capture_output=True,text=True)
    write(EVIDENCE/'GITHUB_PUSH_STATUS.json',dict(status='PUSHED' if result.returncode==0 else 'PENDING_PUSH_FAILED',time=now(),branch=expected,commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),error=result.stderr[-1500:] if result.returncode else ''))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    if args.watch:
        main_pid=ma_pid=cai_pid=None
        previous_supplement_count=None
        while True:
            main_state=read(EXEC/'STATUS.json') if (EXEC/'STATUS.json').exists() else {}
            ma_state=read(EXEC/'MA_STATUS.json') if (EXEC/'MA_STATUS.json').exists() else {}
            cai_registered=(EVIDENCE/'CAI_REGISTRATION.json').exists()
            cai_state=read(EXEC/'CAI_STATUS.json') if (EXEC/'CAI_STATUS.json').exists() else {}
            main_pid=main_state.get('pid',main_pid)
            ma_pid=ma_state.get('pid',ma_pid)
            cai_pid=cai_state.get('pid',cai_pid)
            main_finished=main_state.get('phase')=='REGISTERED_QUEUE_FINISHED_ACCEPTANCE_SEPARATE' or bool(main_pid and not running(main_pid))
            ma_finished=ma_state.get('phase')=='MA_SOURCE_QUEUE_FINISHED' or bool(ma_pid and not running(ma_pid))
            cai_finished=not cai_registered or (bool(cai_state) and not running(cai_pid))
            probe_registered=(EVIDENCE/'FCN_SOURCE_PROBE_REGISTRATION.json').exists()
            probe_state=read(EXEC/'FCN_PROBE_STATUS.json') if (EXEC/'FCN_PROBE_STATUS.json').exists() else {}
            probe_finished=not probe_registered or (bool(probe_state) and not running(probe_state.get('pid')))
            wifi_registered=(EVIDENCE/'WIFI_REPAIR_REGISTRATION.json').exists()
            wifi_state=read(EXEC/'WIFI_STATUS.json') if (EXEC/'WIFI_STATUS.json').exists() else {}
            wifi_finished=not wifi_registered or (bool(wifi_state) and not running(wifi_state.get('pid')))
            supplement_registered=(EVIDENCE/'LORA_SUPPLEMENT_REGISTRATION.json').exists()
            supplement_state=read(EXEC/'LORA_SUPPLEMENT_STATUS.json') if (EXEC/'LORA_SUPPLEMENT_STATUS.json').exists() else {}
            supplement_finished=not supplement_registered or (bool(supplement_state) and not running(supplement_state.get('pid')))
            supplement_jobs=read(EVIDENCE/'LORA_SUPPLEMENT_REGISTRATION.json')['jobs'] if supplement_registered else []
            supplement_count=sum((RUNS/job['id']/'result.json').exists() for job in supplement_jobs)
            if main_finished and ma_finished and cai_finished and probe_finished and wifi_finished and supplement_finished and not running(main_pid) and not running(ma_pid):
                break
            # Keep source evidence and coverage current during long local queues.
            # At the last fit the runner exports itself; avoid competing writers.
            if supplement_count!=previous_supplement_count and 0<supplement_count<len(supplement_jobs):
                try:
                    command('export.py')
                except Exception as error:
                    write(EXEC/'PROGRESS_EXPORT_FAILURE.json',dict(time=now(),error=repr(error),completed=supplement_count))
                previous_supplement_count=supplement_count
            write(EXEC/'REPORTING_STATUS.json',dict(time=now(),phase='WAITING_FOR_REGISTERED_LOCAL_WORKERS',main_phase=main_state.get('phase'),ma_phase=ma_state.get('phase'),cai_phase=cai_state.get('phase'),source_probe_phase=probe_state.get('phase'),wifi_phase=wifi_state.get('phase'),lora_supplement_phase=supplement_state.get('phase'),lora_supplement_completed=supplement_count,lora_supplement_registered=len(supplement_jobs),automatic_scientific_completion_claim=False))
            time.sleep(30)
    failures=[]
    for script in ('ma_evaluate.py','verify_frozen.py','review_cai_native.py','audit_historical_wifi.py','review_historical_wifi.py','review_historical_lora.py','profile_models.py','benchmark.py','export.py','write_detailed_report.py'):
        try:
            command(script)
        except Exception as error:
            failures.append(dict(stage=script,error=repr(error)))
    write(EVIDENCE/'FINALIZATION_ERRORS.json',dict(time=now(),errors=failures))
    path=archive()
    push()
    try:
        from upload_archive import upload
        upload(path)
    except Exception as error:
        write(EVIDENCE/'GITHUB_ARCHIVE_STATUS.json',dict(status='PENDING_UPLOAD_FAILED',time=now(),
              error_type=type(error).__name__,error=str(error)[:500],archive_paths=[str(item) for item in path]))
    push()
    write(EXEC/'REPORTING_STATUS.json',dict(time=now(),phase='EXECUTION_EVIDENCE_ARCHIVED_ACCEPTANCE_SEPARATE',archive=str(path),errors=failures,scientific_acceptance=read(RESULTS/'EXTERNAL_COMPLETION_CHECK.json')['status']))


if __name__=='__main__':
    main()
