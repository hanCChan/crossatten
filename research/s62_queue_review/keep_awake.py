"""Temporary AC-only Windows idle-sleep request while the existing training PID lives."""
from qreview_common import *
import ctypes,time,sys
from ctypes import wintypes


class PowerStatus(ctypes.Structure):
    _fields_=[('ACLineStatus',wintypes.BYTE),('BatteryFlag',wintypes.BYTE),('BatteryLifePercent',wintypes.BYTE),('SystemStatusFlag',wintypes.BYTE),
        ('BatteryLifeTime',wintypes.DWORD),('BatteryFullLifeTime',wintypes.DWORD)]


def main(pid):
    api=ctypes.WinDLL('kernel32',use_last_error=True)
    api.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];api.OpenProcess.restype=wintypes.HANDLE
    api.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
    api.CloseHandle.argtypes=[wintypes.HANDLE]
    api.SetThreadExecutionState.argtypes=[wintypes.DWORD];api.SetThreadExecutionState.restype=wintypes.DWORD
    handle=api.OpenProcess(0x1000,False,pid)
    if not handle:raise RuntimeError('Training PID is unavailable')
    requested=False
    try:
        while True:
            code=wintypes.DWORD()
            if not api.GetExitCodeProcess(handle,ctypes.byref(code)) or code.value!=259:break
            power=PowerStatus();ok=api.GetSystemPowerStatus(ctypes.byref(power))
            active=bool(ok and power.ACLineStatus==1)
            flags=0x80000000 | (0x00000001 if active else 0)
            if not api.SetThreadExecutionState(flags):raise ctypes.WinError(ctypes.get_last_error())
            requested=active
            write(EXEC/'KEEP_AWAKE_STATUS.json',dict(time=now(),training_pid=pid,AC_connected=active,idle_system_sleep_request_active=active,
                display_sleep_unchanged=True,permanent_power_settings_changed=False,release='when this helper exits, training ends, or AC is disconnected'))
            time.sleep(20)
    finally:
        api.SetThreadExecutionState(0x80000000);api.CloseHandle(handle)
        write(EXEC/'KEEP_AWAKE_STATUS.json',dict(time=now(),training_pid=pid,idle_system_sleep_request_active=False,status='RELEASED'))


if __name__=='__main__':main(int(sys.argv[1]))
