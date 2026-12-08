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


def archive():
    paths={}
    for path in HERE.rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts and path.suffix not in ('.pyc','.tmp'):
            paths[path.relative_to(ROOT).as_posix()]=path
    for folder in RUNS.iterdir():
        if not folder.is_dir():
            continue
        for stage in (folder,folder/'teacher',folder/'student'):
            for name in ('model.pt','result.json','history.csv','config.json','source_predictions.npz'):
                path=stage/name
                if path.is_file():
                    paths['execution/runs/'+path.relative_to(RUNS).as_posix()]=path
    for path in EXEC.glob('*.log'):
        paths['execution/logs/'+path.name]=path
    for path in (EXEC/'v1_startup_failures').glob('*.json'):
        paths['execution/startup_failures/'+path.name]=path
    for name in ('failures','ma_failures','cai_failures'):
        for path in (EXEC/name).glob('*.json'):
            paths['execution/'+name+'/'+path.name]=path
    for name in ('ACCESS.jsonl','STATUS.json','MA_STATUS.json','CAI_STATUS.json'):
        if (EXEC/name).is_file():
            paths['execution/'+name]=EXEC/name
    inventory=[dict(archive_path=name,bytes=path.stat().st_size,sha256=digest(path)) for name,path in sorted(paths.items())]
    output=EXEC/'archive'
    output.mkdir(exist_ok=True)
    manifest=output/'FILES.json'
    write(manifest,dict(time=now(),files=inventory,raw_IQ_included=False,optimizer_recovery_states_included=False,qualified_completion=read(RESULTS/'EXTERNAL_COMPLETION_CHECK.json')['status']))
    temporary=output/'s65plus_execution_snapshot.zip'
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as target:
        target.write(manifest,'FILES.json')
        for name,path in sorted(paths.items()):
            target.write(path,name)
    checksum=digest(temporary)
    path=output/f's65plus_execution_{checksum[:12]}.zip'
    if path.exists():
        if digest(path)!=checksum:
            raise ValueError('Archive identity collision')
        temporary.unlink()
    else:
        temporary.replace(path)
    write(EVIDENCE/'EXECUTION_ARCHIVE.json',dict(status='LOCAL_BYTE_EXACT_ARCHIVE_CREATED',time=now(),path=str(path),sha256=checksum,bytes=path.stat().st_size,files=len(paths),raw_IQ_included=False,scientific_acceptance=read(RESULTS/'EXTERNAL_COMPLETION_CHECK.json')['status']))
    return path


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
            if main_finished and ma_finished and cai_finished and not running(main_pid) and not running(ma_pid):
                break
            write(EXEC/'REPORTING_STATUS.json',dict(time=now(),phase='WAITING_FOR_REGISTERED_LOCAL_WORKERS',main_phase=main_state.get('phase'),ma_phase=ma_state.get('phase'),cai_phase=cai_state.get('phase'),automatic_scientific_completion_claim=False))
            time.sleep(30)
    failures=[]
    for script in ('ma_evaluate.py','verify_frozen.py','profile_models.py','benchmark.py','export.py'):
        try:
            command(script)
        except Exception as error:
            failures.append(dict(stage=script,error=repr(error)))
    write(EVIDENCE/'FINALIZATION_ERRORS.json',dict(time=now(),errors=failures))
    path=archive()
    push()
    from upload_archive import upload
    upload(path)
    push()
    write(EXEC/'REPORTING_STATUS.json',dict(time=now(),phase='EXECUTION_EVIDENCE_ARCHIVED_ACCEPTANCE_SEPARATE',archive=str(path),errors=failures,scientific_acceptance=read(RESULTS/'EXTERNAL_COMPLETION_CHECK.json')['status']))


if __name__=='__main__':
    main()
