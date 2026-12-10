"""Finish the already authorized cohort report and GitHub archive after training exits."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PUB = HERE / "results"
EXEC = Path("D:/crossatten/.execution-s66-osu-cfo")
STATUS = EXEC / "FINALIZATION_STATUS.json"
BRANCH = "exp/s65-final-experiment-acceptance"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def process_alive(pid):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetExitCodeProcess.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return False
    try:
        exit_code = wintypes.DWORD()
        return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(exit_code)) and exit_code.value == 259)
    finally:
        kernel.CloseHandle(handle)


def status(phase, **extra):
    value = dict(phase=phase, pid=os.getpid(), time=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"), **extra)
    temporary = STATUS.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(STATUS)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def run(*args):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")
    return subprocess.run(list(args), cwd=ROOT, env=env, check=True, capture_output=True, text=True, encoding="utf-8").stdout.strip()


def push():
    for attempt in range(3):
        try:
            run("git", "push", "origin", "HEAD:refs/heads/" + BRANCH)
            commit = run("git", "rev-parse", "HEAD")
            remote = run("git", "ls-remote", "origin", "refs/heads/" + BRANCH).split()[0]
            assert remote == commit
            return commit
        except subprocess.CalledProcessError:
            if attempt == 2:
                raise
            time.sleep(20)


def commit_selected(message, paths):
    assert run("git", "branch", "--show-current") == BRANCH, "Current branch changed"
    staged = run("git", "diff", "--cached", "--name-only")
    assert not staged, "Existing staged changes need review before finalization"
    run("git", "add", "--", *paths)
    run("git", "diff", "--cached", "--check")
    if run("git", "diff", "--cached", "--name-only"):
        run("git", "commit", "-m", message)
    return push()


def main():
    if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
        raise ctypes.WinError()
    try:
        status("WAITING_FOR_REGISTERED_TRAINING_AND_EVALUATION")
        while True:
            recovery = read(EXEC / "RECOVERY_STATUS.json")
            if recovery["status"] == "FAILED":
                raise RuntimeError("Registered training failed; see RECOVERY_STATUS.json")
            if recovery["status"] == "COMPLETE":
                break
            if not process_alive(recovery["pid"]):
                raise RuntimeError("Training process exited without completion; resume the saved source checkpoint")
            time.sleep(20)
        status("INDEPENDENTLY_VERIFYING_RESULTS")
        run(sys.executable, str(HERE / "report_cfo_ablation.py"))
        status("PACKAGING_VERIFIED_CHECKPOINTS")
        run(sys.executable, str(HERE / "package_cfo_ablation.py"))
        paths = [str(p.relative_to(ROOT)).replace("\\", "/") for p in sorted(PUB.glob("OSU_CFO_ABLATION*")) if p.is_file()]
        paths.append("research/s52_balance/results/cfo_fits")
        status("PUSHING_COMPLETE_SUPPLEMENTAL_RESULTS")
        source_commit = commit_selected("Complete all six OSU no-CFO fits and paired mechanism evaluation", paths)
        status("PUBLISHING_VERIFIED_WEIGHT_ARCHIVE", source_commit=source_commit)
        run(sys.executable, str(HERE / "publish_cfo_archive.py"), "--commit", source_commit)
        final_commit = commit_selected("Record verified OSU no-CFO GitHub weight archive",
            ["research/s52_balance/results/OSU_CFO_ABLATION_GITHUB_ARCHIVE_STATUS.json"])
        archive = read(PUB / "OSU_CFO_ABLATION_GITHUB_ARCHIVE_STATUS.json")
        status("COMPLETE_PUSHED_AND_ARCHIVED", source_commit=source_commit, final_commit=final_commit,
               release_url=archive["release_url"], archive_sha256=archive["sha256"])
    except BaseException:
        status("FAILED_REQUIRES_REVIEW", error=traceback.format_exc())
        raise
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
