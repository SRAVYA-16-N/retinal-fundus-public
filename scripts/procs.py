"""Job process control shared by scripts/run_campaign.py and scripts/interrupt_check.py.

- `spawn`: each job starts in its own session/process group on POSIX, so the job and its DataLoader
  workers can be found (`group_members`, via /proc on Linux) and cleaned up together.
- `interrupt`: SIGINT to the job's main process (src.train records the interruption in FAILED_*.json
  and keeps the last epoch checkpoint), wait `grace` seconds, then SIGKILL the whole group if needed;
  afterwards any group members still alive are waited for briefly and then swept with SIGKILL. The
  returned record says whether escalation or a sweep was needed, so a check can require neither.
On Windows (local tests only) there are no process groups: `interrupt` falls back to terminate/kill,
which ends only the job's main process (its children are not reached; see `pid_alive`).
- `pid_alive`: process-existence check that never signals the target (on Windows `os.kill(pid, 0)` would
  send CTRL_C_EVENT, so it uses OpenProcess/GetExitCodeProcess instead).
- `replace_with_retry`: `os.replace` that retries only the transient Windows sharing violations
  (WinError 5 "access denied" / 32 "in use") raised while another program, e.g. the OneDrive sync client
  or an antivirus scanner, briefly holds the destination; bounded, every other error raises at once.
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path

POSIX = os.name != "nt"
TRANSIENT_WINERRORS = (5, 32)  # ERROR_ACCESS_DENIED, ERROR_SHARING_VIOLATION


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if POSIX:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True
    import ctypes

    k32 = ctypes.windll.kernel32
    handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(handle, ctypes.byref(code))
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    finally:
        k32.CloseHandle(handle)


def wait_gone(pids: list[int], timeout: float = 15.0) -> list[int]:
    """Wait until every pid has fully terminated; return those still alive at the timeout.

    On Windows this waits on the process object (WaitForSingleObject), which is signalled only after
    termination has completed and the process's handles are closed. GetExitCodeProcess (`pid_alive`) can
    report an exit code slightly earlier, while e.g. a venv launcher's interpreter child is still being
    torn down and still holds an inherited log handle.
    """
    deadline = time.time() + timeout
    if POSIX:
        left = [p for p in pids if pid_alive(p)]
        while left and time.time() < deadline:
            time.sleep(0.05)
            left = [p for p in left if pid_alive(p)]
        return left
    import ctypes

    k32 = ctypes.windll.kernel32
    left = []
    for pid in pids:
        handle = k32.OpenProcess(0x00100000 | 0x1000, False, pid)  # SYNCHRONIZE | QUERY_LIMITED_INFORMATION
        if not handle:
            continue  # no such process any more
        try:
            ms = max(0, int((deadline - time.time()) * 1000))
            if k32.WaitForSingleObject(handle, ms) != 0:  # WAIT_OBJECT_0
                left.append(pid)
        finally:
            k32.CloseHandle(handle)
    return left


def replace_with_retry(src: Path, dst: Path, attempts: int = 10, base_delay: float = 0.05) -> int:
    """os.replace(src, dst); retry only transient Windows sharing violations. Returns the retries used."""
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return i
        except PermissionError as e:
            if POSIX or getattr(e, "winerror", None) not in TRANSIENT_WINERRORS or i == attempts - 1:
                raise
            time.sleep(min(base_delay * 2 ** i, 1.0))
    raise AssertionError("unreachable")


def spawn(cmd: list[str], env: dict, log, cwd: Path) -> subprocess.Popen:
    return subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=POSIX)


def group_members(pgid: int) -> list[int]:
    """Live (non-zombie) processes whose process group is `pgid` (Linux /proc; [] elsewhere)."""
    proc = Path("/proc")
    if not proc.is_dir():
        return []
    out = []
    for p in proc.iterdir():
        if not p.name.isdigit():
            continue
        try:
            stat = (p / "stat").read_text()
        except OSError:
            continue
        fields = stat[stat.rindex(")") + 2:].split()  # after "pid (comm) "
        if fields[0] != "Z" and int(fields[2]) == pgid:
            out.append(int(p.name))
    return out


def send_interrupt(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if POSIX:
        proc.send_signal(signal.SIGINT)
    else:
        proc.terminate()


def finish_interrupt(proc: subprocess.Popen, grace: float, sweep_wait: float = 30.0) -> dict:
    """Wait for an interrupted job; escalate and sweep its process group if needed."""
    rec = {"escalated": False, "leftover_before_sweep": [], "leftover_after_sweep": []}
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        rec["escalated"] = True
        if POSIX:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            proc.kill()
        proc.wait()
    rec["returncode"] = proc.returncode
    if POSIX:
        t0 = time.time()
        left = group_members(proc.pid)
        while left and time.time() - t0 < sweep_wait:  # workers normally exit on their own
            time.sleep(0.5)
            left = group_members(proc.pid)
        rec["leftover_before_sweep"] = left
        if left:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            time.sleep(1.0)
        rec["leftover_after_sweep"] = group_members(proc.pid)
    return rec


def interrupt(proc: subprocess.Popen, grace: float) -> dict:
    send_interrupt(proc)
    return finish_interrupt(proc, grace)
