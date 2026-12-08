"""Hold Windows awake until both training and finalization processes exit.

Uses process-bound power requests and a refreshed thread execution state. No
power-plan setting is changed; Windows releases requests if this guard exits.
"""
import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timedelta, timezone
import json
import msvcrt
import os
from pathlib import Path
import time

EXEC = Path('D:/crossatten/.execution-s65plus')
STATUS = EXEC/'SLEEP_GUARD_STATUS.json'
SYSTEM_REQUIRED = 0
EXECUTION_REQUIRED = 3
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


class DetailedReason(ctypes.Structure):
    _fields_ = [('module', wintypes.HMODULE), ('reason_id', wintypes.ULONG),
                ('count', wintypes.ULONG), ('strings', ctypes.POINTER(wintypes.LPWSTR))]


class ReasonUnion(ctypes.Union):
    _fields_ = [('simple', wintypes.LPWSTR), ('detailed', DetailedReason)]


class ReasonContext(ctypes.Structure):
    _fields_ = [('version', wintypes.ULONG), ('flags', wintypes.DWORD), ('reason', ReasonUnion)]


def api():
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.PowerCreateRequest.argtypes = [ctypes.POINTER(ReasonContext)]
    kernel.PowerCreateRequest.restype = wintypes.HANDLE
    for name in ('PowerSetRequest', 'PowerClearRequest'):
        method = getattr(kernel, name)
        method.argtypes = [wintypes.HANDLE, ctypes.c_int]
        method.restype = wintypes.BOOL
    kernel.SetThreadExecutionState.argtypes = [wintypes.DWORD]
    kernel.SetThreadExecutionState.restype = wintypes.DWORD
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetExitCodeProcess.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    return kernel


def write_status(**values):
    record = dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
                  guard_pid=os.getpid(), power_plan_changed=False,
                  display_sleep_unchanged=True, applies_on_AC_and_battery=True, **values)
    temporary = STATUS.with_suffix('.tmp')
    try:
        temporary.write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
        temporary.replace(STATUS)
    except OSError as error:
        # A transient telemetry write failure must not release the power request.
        print('Status write failed: '+str(error), flush=True)
    return record


def run(pids, probe=False):
    kernel = api()
    handles = {}
    request = None
    enabled = []
    try:
        for pid in dict.fromkeys(pids):
            handle = kernel.OpenProcess(0x1000, False, pid)
            if handle:
                handles[pid] = handle
        if not handles:
            raise RuntimeError('No live training/finalization process to protect')
        reason = ReasonContext()
        reason.version, reason.flags = 0, 1
        reason.reason.simple = 'crossatten: registered training and experimental evidence finalization'
        request = kernel.PowerCreateRequest(ctypes.byref(reason))
        if not request or request == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        for kind in (SYSTEM_REQUIRED, EXECUTION_REQUIRED):
            if not kernel.PowerSetRequest(request, kind):
                raise ctypes.WinError(ctypes.get_last_error())
            enabled.append(kind)
        while True:
            live = []
            for pid, handle in handles.items():
                code = wintypes.DWORD()
                if kernel.GetExitCodeProcess(handle, ctypes.byref(code)) and code.value == 259:
                    live.append(pid)
            if not live:
                break
            previous_state = kernel.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
            if not previous_state:
                raise ctypes.WinError(ctypes.get_last_error())
            record = write_status(status='PROBE_PASS' if probe else 'ACTIVE', tracked_pids=list(handles),
                                 active_pids=live, system_required=True, execution_required=True,
                                 thread_system_required=True, refresh_seconds=15,
                                 release='Automatically after all tracked processes exit')
            if probe:
                print(json.dumps(record), flush=True)
                break
            if len(live) == len(handles):
                # Also refresh while the user is away; no dependency on this chat.
                time.sleep(15)
            else:
                time.sleep(5)
    finally:
        kernel.SetThreadExecutionState(ES_CONTINUOUS)
        if request and request != ctypes.c_void_p(-1).value:
            for kind in reversed(enabled):
                kernel.PowerClearRequest(request, kind)
            kernel.CloseHandle(request)
        for handle in handles.values():
            kernel.CloseHandle(handle)
        if not probe:
            write_status(status='RELEASED', tracked_pids=list(handles), active_pids=[],
                         system_required=False, execution_required=False, thread_system_required=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pid', type=int, action='append')
    parser.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    EXEC.mkdir(parents=True, exist_ok=True)
    if args.probe:
        run([os.getpid()], probe=True)
        return
    if not args.pid:
        parser.error('At least one --pid is required')
    with (EXEC/'sleep_guard.lock').open('a+b') as lock:
        if lock.seek(0, 2) == 0:
            lock.write(b'0')
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            run(args.pid)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == '__main__':
    main()
