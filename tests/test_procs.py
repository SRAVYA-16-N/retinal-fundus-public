"""Process/file lifecycle helpers (scripts/procs.py): liveness without signalling, bounded transient replace."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import procs  # noqa: E402


def test_pid_alive_never_signals_and_detects_exit() -> None:
    assert procs.pid_alive(os.getpid())
    assert not procs.pid_alive(0) and not procs.pid_alive(-1)
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert procs.pid_alive(p.pid)
        assert procs.pid_alive(p.pid) and p.poll() is None  # the check itself must not stop the process
    finally:
        p.kill()
        p.wait()
    assert not procs.pid_alive(p.pid)


def _perm_error(winerror: int) -> PermissionError:
    e = PermissionError(13, "Access is denied")
    e.winerror = winerror  # set explicitly so the test is independent of the platform's OSError mapping
    return e


def test_replace_retries_only_transient_windows_sharing_errors(tmp_path: Path, monkeypatch) -> None:
    real = os.replace
    calls = {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise _perm_error(32)
        return real(src, dst)

    (tmp_path / "a").write_text("x")
    monkeypatch.setattr(procs.os, "replace", flaky)
    if procs.POSIX:  # no Windows sharing semantics: raise at once
        with pytest.raises(PermissionError):
            procs.replace_with_retry(tmp_path / "a", tmp_path / "b", base_delay=0.001)
        assert calls["n"] == 1
    else:
        assert procs.replace_with_retry(tmp_path / "a", tmp_path / "b", base_delay=0.001) == 2
        assert (tmp_path / "b").read_text() == "x"


def test_replace_retry_is_bounded_and_other_errors_raise_immediately(tmp_path: Path, monkeypatch) -> None:
    calls = {"n": 0}

    def always(winerror):
        def f(src, dst):
            calls["n"] += 1
            raise _perm_error(winerror)
        return f

    src, dst = tmp_path / "a", tmp_path / "b"
    src.write_text("new")
    dst.write_text("previous-valid-summary")
    monkeypatch.setattr(procs.os, "replace", always(5))
    with pytest.raises(PermissionError):
        procs.replace_with_retry(src, dst, attempts=4, base_delay=0.001)
    assert calls["n"] == (1 if procs.POSIX else 4)
    assert dst.read_text() == "previous-valid-summary"  # a failed replace never damages the prior summary
    calls["n"] = 0
    monkeypatch.setattr(procs.os, "replace", always(1))  # not a sharing violation
    with pytest.raises(PermissionError):
        procs.replace_with_retry(src, dst, attempts=4, base_delay=0.001)
    assert calls["n"] == 1
    monkeypatch.undo()
    with pytest.raises(FileNotFoundError):
        procs.replace_with_retry(tmp_path / "missing", tmp_path / "b")


def test_wait_gone_waits_for_full_termination() -> None:
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    assert procs.wait_gone([p.pid], timeout=0.2) == [p.pid]  # still running: reported
    p.kill()
    assert procs.wait_gone([p.pid], timeout=15) == []
    p.wait()
    assert procs.wait_gone([999999999], timeout=0.1) == []  # unknown pid counts as gone
