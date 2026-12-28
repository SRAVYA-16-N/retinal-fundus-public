"""Session A interruption/resume preflight with a fake trainer that checkpoints and resumes (CPU).

The real verdict comes only from Linux (Kaggle): there the deadline path sends SIGINT to the job's own
process group. On Windows the same orchestration uses terminate(), so the interruption is not recorded
and the check must report FAIL ("never a pass") while every other step still works.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import interrupt_check as IC  # noqa: E402
import procs  # noqa: E402

FAKE = r'''
import argparse, hashlib, json, os, subprocess, sys, time, yaml
from pathlib import Path
import torch
ap = argparse.ArgumentParser()
for k in ("--config", "--seed", "--epochs", "--dataset", "--gpu", "--out", "--num-workers", "--cache", "--profile",
          "--crop-cache"):
    ap.add_argument(k)
a = ap.parse_args()
c = {"views": "global", "fusion": None, **yaml.safe_load(open(a.config))}
fusion = f"_{c['fusion']}" if c["views"] == "dual" else ""
view = "" if c["views"] == "global" else f"_{c['views']}"
d = Path(a.out) / f"{c['experiment']}_{c['model']}{view}{fusion}_{a.dataset}_lr{float(c['lr']):g}_s{a.seed}"
d.mkdir(parents=True, exist_ok=True)
(d / "config.json").write_text("{}")
# stands in for a DataLoader worker: a child that does not hold the job's log handle (stdio -> DEVNULL) and
# records its pid so the test can verify cleanup (Linux: the process-group sweep) or reap it (Windows rehearsal)
worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], stdin=subprocess.DEVNULL,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
(d / f"worker_{worker.pid}.pid").write_text(str(worker.pid))
start, hist = 0, []
try:
    if (d / "last.pt").exists():
        ck = torch.load(d / "last.pt", weights_only=False)
        start, hist = ck["state"]["epoch"] + 1, ck["history"]
        print("resumed from epoch", ck["state"]["epoch"], flush=True)
    for e in range(start, int(a.epochs)):
        time.sleep(0.5)
        hist.append({"epoch": e, "seconds": 10.0 + e, "peak_mem_gib": 1.0})
        (d / "history.csv").write_text("epoch,seconds,peak_mem_gib\n" + "".join(
            f"{h['epoch']},{h['seconds']},{h['peak_mem_gib']}\n" for h in hist))
        torch.save({"state": {"epoch": e}, "history": hist}, d / "last.pt.tmp")
        os.replace(d / "last.pt.tmp", d / "last.pt")
        time.sleep(20.0 if e == 0 and start == 0 else 0.1)  # interruption window after the first checkpoint
except KeyboardInterrupt:
    (d / "FAILED_20261016T000000.json").write_text(json.dumps({"error": "KeyboardInterrupt()"}))
    worker.kill()
    sys.exit(130)
worker.kill()
(d / "best.pt").write_bytes(b"w")
(d / "COMPLETE.json").write_text(json.dumps({"artifacts_sha256": {
    "best.pt": hashlib.sha256(b"w").hexdigest(),
    "history.csv": hashlib.sha256((d / "history.csv").read_bytes()).hexdigest()}}))
'''


def test_interrupt_check_orchestration(tmp_path: Path) -> None:
    fake = tmp_path / "fake_train.py"
    fake.write_text(FAKE, encoding="utf-8")
    try:
        rc = IC.main(["--out", str(tmp_path / "ic"), "--crop-cache", str(tmp_path / "crops"), "--grace", "20",
                      "--timeout", "120", "--train-cmd", f"{sys.executable} {fake}"])
    finally:
        worker_pids = [int(p.read_text()) for p in (tmp_path / "ic").rglob("worker_*.pid")]
        orphans = [pid for pid in worker_pids if procs.pid_alive(pid)]
        for pid in orphans:  # only pids this test's fake jobs recorded
            os.kill(pid, signal.SIGKILL if procs.POSIX else signal.SIGTERM)
        left = procs.wait_gone(worker_pids, timeout=15)
    assert len(worker_pids) == 4  # one worker per launch: 2 jobs x (first run + resumed run)
    assert left == [], "test-created worker processes left behind"
    if procs.POSIX:  # the process-group sweep must have removed the interrupted jobs' workers already
        assert orphans == []
    else:  # Windows terminate() reaches only the job process: exactly the two interrupted jobs' workers remain
        assert len(orphans) == 2
    rep = json.loads((tmp_path / "ic" / "interrupt_check.json").read_text())
    assert set(rep["jobs"]) == {"resnet50:global", "vmamba_t:dual"}
    for r in rep["jobs"].values():
        assert r["interrupted_mid_run"] and r["last_pt_usable"] and r["checkpoint_epoch"] == 0
        assert r["resumed_message"] and r["completed_and_verified"] and r["contiguous_history"]
        assert r["resume_returncode"] == 0
    assert rep["measured"]["vmamba_t:dual"]["first"] == 10.0 and rep["measured"]["vmamba_t:dual"]["steady_max"] == 12.0
    if procs.POSIX:  # Linux: SIGINT is recorded, workers are gone, the check passes
        assert rc == 0 and rep["passed"]
        assert all(r["recorded_as_interrupted"] and r["no_leftover_processes"] for r in rep["jobs"].values())
    else:  # Windows rehearsal: terminate() leaves no interruption record -> never a pass
        assert rc == 1 and not rep["passed"] and "never a pass" in rep["note"]
        assert all(r["state_after_interrupt"] == "incomplete" for r in rep["jobs"].values())
