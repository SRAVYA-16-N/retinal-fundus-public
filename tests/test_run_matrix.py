"""Matrix runner orchestration with a fake trainer (no GPU, no data)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_matrix as RM  # noqa: E402

pytest.importorskip("torch")

FAKE = r'''
import argparse, hashlib, json, os, sys, time
from pathlib import Path
sys.path.insert(0, {repo!r})
from src.train import load_config, run_id
ap = argparse.ArgumentParser()
ap.add_argument("--config"); ap.add_argument("--seed", type=int); ap.add_argument("--gpu"); ap.add_argument("--out")
ap.add_argument("--lr", type=float, default=None)
a, _ = ap.parse_known_args()
cfg = load_config(Path(a.config), {{"seed": a.seed, "lr": a.lr}})
rid = run_id(cfg)
d = Path(a.out) / rid; d.mkdir(parents=True, exist_ok=True)
def emit(**event):
    # one complete file per event under a unique name (no shared file between concurrent fake jobs)
    ev_dir = Path(a.out) / "events"
    ev_dir.mkdir(parents=True, exist_ok=True)
    seq_ns = time.monotonic_ns()
    name = f"{{rid}}.{{os.getpid()}}.{{event['ev']}}.{{seq_ns}}"
    tmp = ev_dir / f".{{name}}.tmp"
    tmp.write_text(json.dumps({{"rid": rid, "t": time.time(), "seq_ns": seq_ns,
                                "pid": os.getpid(), **event}}))
    os.replace(tmp, ev_dir / f"{{name}}.json")
emit(ev="start", gpu=os.environ["CUDA_VISIBLE_DEVICES"])
time.sleep(cfg.get("sleep", 0.3))
emit(ev="end")
if cfg.get("behaviour") == "fail":
    sys.exit(3)
(d / "best.pt").write_bytes(b"weights")
done = {{"artifacts_sha256": {{"best.pt": hashlib.sha256(b"weights").hexdigest()}}}}
(d / "COMPLETE.json").write_text(json.dumps(done))
'''


@pytest.fixture()
def setup(tmp_path: Path):
    repo = str(Path(__file__).resolve().parents[1])
    fake = tmp_path / "fake_train.py"
    fake.write_text(FAKE.format(repo=repo), encoding="utf-8")
    ok = (tmp_path / "ok.yaml")
    ok.write_text("model: fakeok\ndataset: chaksu\n", encoding="utf-8")
    bad = tmp_path / "bad.yaml"
    bad.write_text("model: fakebad\ndataset: chaksu\nbehaviour: fail\n", encoding="utf-8")
    return tmp_path, fake.as_posix(), ok.as_posix(), bad.as_posix()


def _run(tmp, fake, jobs_text, gpus="0,1"):
    jobs = tmp / "jobs.txt"
    jobs.write_text(jobs_text, encoding="utf-8")
    return RM.main(["--jobs", str(jobs), "--gpus", gpus, "--out", str(tmp / "runs"), "--poll", "0.05",
                    "--train-cmd", f"{sys.executable} {fake}"])


def _events(tmp):
    """All fake-job events, ordered by the cross-process monotonic clock; end wins exact ties."""
    d = tmp / "runs" / "events"
    evs = [json.loads(p.read_text()) for p in d.glob("*.json")] if d.exists() else []
    return sorted(evs, key=lambda e: (e["seq_ns"], e["ev"], e["rid"], e["pid"]))


def test_bounded_concurrency_gpu_pinning_and_skip_on_rerun(setup) -> None:
    tmp, fake, ok, _ = setup
    jobs = "".join(f"{ok} {s}\n" for s in (1, 2, 3, 4, 5))
    assert _run(tmp, fake, jobs) == 0
    ev = _events(tmp)
    assert {e["gpu"] for e in ev if e["ev"] == "start"} == {"0", "1"}
    # at most two jobs overlap at any time
    points = sorted((e["seq_ns"], 1 if e["ev"] == "start" else -1) for e in ev)
    level = peak = 0
    for _, d in points:
        level += d
        peak = max(peak, level)
    assert peak <= 2
    # second invocation: all verified complete -> nothing relaunched
    assert _run(tmp, fake, jobs) == 0
    assert len([e for e in _events(tmp) if e["ev"] == "start"]) == 5
    led = [json.loads(l) for l in (tmp / "runs" / "ledger.jsonl").read_text().splitlines()]
    assert sum(e["event"] == "skipped_complete" for e in led) == 5


def test_failures_propagate_and_others_still_run(setup) -> None:
    tmp, fake, ok, bad = setup
    assert _run(tmp, fake, f"{bad} 1\n{ok} 2\n") == 1
    led = [json.loads(l) for l in (tmp / "runs" / "ledger.jsonl").read_text().splitlines()]
    ends = {e["run_id"]: e for e in led if e["event"] == "end"}
    assert any(e["returncode"] == 3 for e in ends.values()) and any(e["status"] == "complete" for e in ends.values())


def test_stale_completion_marker_is_a_hard_error(setup) -> None:
    tmp, fake, ok, _ = setup
    assert _run(tmp, fake, f"{ok} 7\n") == 0
    rid = RM.job_run_id([ok, "7"])
    (tmp / "runs" / rid / "best.pt").unlink()
    with pytest.raises(RM.StaleCompletion):
        _run(tmp, fake, f"{ok} 7\n")


def test_duplicate_jobs_and_live_locks_refused(setup) -> None:
    tmp, fake, ok, _ = setup
    with pytest.raises(SystemExit, match="duplicate"):
        _run(tmp, fake, f"{ok} 1\n{ok} 1\n")
    rid = RM.job_run_id([ok, "9"])
    lock = RM.acquire_lock(tmp / "runs", rid)  # held by this (live) process
    with pytest.raises(RuntimeError, match="already running"):
        RM.acquire_lock(tmp / "runs", rid)
    lock.unlink()


def test_runner_failure_reaps_running_jobs_and_releases_files(setup, monkeypatch) -> None:
    import shutil

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import procs

    tmp, fake, ok, _ = setup
    slow = tmp / "slow.yaml"
    slow.write_text("model: fakeslow\ndataset: chaksu\nsleep: 60\n", encoding="utf-8")
    real = RM.completion_status
    calls = {"n": 0}

    def failing(run_dir):
        calls["n"] += 1
        if calls["n"] > 2:  # the two queue checks pass; reaping the first finished job fails
            raise RuntimeError("simulated runner failure")
        return real(run_dir)

    monkeypatch.setattr(RM, "completion_status", failing)
    with pytest.raises(RuntimeError, match="simulated"):
        _run(tmp, fake, f"{ok} 1\n{slow.as_posix()} 2\n")
    led0 = [json.loads(l) for l in (tmp / "runs" / "ledger.jsonl").read_text().splitlines()]
    # launched processes (on Windows venv launchers) and the jobs' own interpreter processes
    pids = [e["pid"] for e in led0 if e.get("event") == "start"] + [e["pid"] for e in _events(tmp) if e["ev"] == "start"]
    assert len(pids) == 4, pids
    assert procs.wait_gone(pids, timeout=15) == [], "runner left job processes running"
    led = [json.loads(l) for l in (tmp / "runs" / "ledger.jsonl").read_text().splitlines()]
    assert any(e.get("event") == "aborted_runner_cleanup" for e in led)
    assert not list((tmp / "runs" / ".locks").glob("*.lock"))
    shutil.rmtree(tmp / "runs")  # logs closed, nothing holds files
