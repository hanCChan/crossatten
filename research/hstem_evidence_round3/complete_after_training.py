"""Continue from the authorized six-fit runner through report, S48-B, and delivery."""
import argparse
import ctypes
from datetime import datetime
import os
import subprocess
import sys
import time
import traceback
from common import HERE, ROOT, read, write

WORK = HERE/'scratch'/'s46c_completion'
STATUS = WORK/'activity.json'


def status(phase, **details):
    write(STATUS, dict(phase=phase, updated_at=datetime.now().astimezone().isoformat(), **details))


def wait_for_training(pid):
    seal = HERE/'S46C_SEAL.json'
    if seal.exists():
        return
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_ulong,ctypes.c_int,ctypes.c_ulong]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p,ctypes.c_ulong]
    kernel.WaitForSingleObject.restype = ctypes.c_ulong
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    process = kernel.OpenProcess(0x00100000,False,pid)
    if process:
        try:
            while not seal.exists():
                state = kernel.WaitForSingleObject(process, 15_000)
                if state == 0:
                    break
                if state != 258:
                    raise OSError(ctypes.get_last_error(), 'Wait for training failed')
        finally:
            kernel.CloseHandle(process)
    if not seal.exists():
        raise RuntimeError('Training process exited without a six-fit seal. Review logs before resuming.')


def run(script, log):
    path = WORK/(log+'.txt')
    with path.open('ab') as output:
        subprocess.run([sys.executable,'-X','utf8','-u',str(HERE/script)],cwd=ROOT,
                       stdout=output,stderr=subprocess.STDOUT,check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-pid', required=True, type=int)
    args = parser.parse_args()
    WORK.mkdir(parents=True,exist_ok=True)
    lock = WORK/'supervisor.lock'
    fd = os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(fd,'w') as stream:
        stream.write(str(os.getpid())+'\n')
    phase = 'waiting_for_training_seal'
    try:
        status(phase,training_pid=args.train_pid)
        wait_for_training(args.train_pid)
        seal = read(HERE/'S46C_SEAL.json')
        if seal['status']!='ALL_SIX_COMPLETE' or seal['optimizer_steps']!=150000 or len(seal['models'])!=6:
            raise ValueError('Expected six-fit 150000-update seal')
        phase = 'unified_held_out_and_costs'
        status(phase)
        if not (HERE/'S46C_RESULTS.json').exists():
            run('s46c_report.py','heldout_and_costs')
        phase = 's48b_frozen_source'
        status(phase)
        if not (HERE/'S48B_EXECUTION.json').exists():
            run('s48b.py','s48b')
        phase = 'package_and_push'
        status(phase)
        run('report_completed_round.py','publication')
        status('complete',**{key:value for key,value in read(WORK/'delivery.json').items() if key!='phase'})
    except Exception:
        status('failed',failed_phase=phase,traceback=traceback.format_exc())
        raise
    finally:
        lock.unlink()


if __name__=='__main__':
    main()
