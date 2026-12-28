"""Session A preflight: interrupt two real training jobs through the scheduler's deadline path, verify
checkpoint recovery and subprocess cleanup, resume them to completion, and measure epoch times.

    python scripts/interrupt_check.py --out /kaggle/working/interrupt_check --cache /tmp/cache_384 \
        --crop-cache /tmp/crops_pred --profile kaggle --gpus 0,1

Jobs (separate output directory and run ids, never part of the results):
- `configs/integration/resnet50.yaml`, Chaksu, seed 3, 3 epochs, global view, GPU 0;
- `configs/integration/vmamba_t_dual_gate.yaml`, Chaksu, seed 3, 3 epochs, dual view with the predicted
  crop cache (same batching as A3), GPU 1. Its epoch times are the first measured Chaksu dual-view cost.
Each job runs in its own process group with 2 loader workers. After its first epoch checkpoint
(history has 1 row and last.pt exists) it is interrupted exactly as the deadline guard does
(scripts/procs.py: SIGINT, grace, group SIGKILL only if needed). Checks per job:
- interrupted while running; exited within the grace period (no escalation);
- no process of its group left alive afterwards (any leftover before the sweep is reported and fails);
- latest FAILED record is a KeyboardInterrupt -> run state `interrupted` (what the scheduler relaunches);
- last.pt loads, is the epoch-0 state with a 1-row history, and no partial `*.tmp` checkpoint remains;
- relaunched with the identical command it prints `resumed`, exits 0, COMPLETE.json verifies and the
  history is epochs [0, 1, 2].
`interrupt_check.json` records every check and `measured` epoch times for the runtime check
(run_campaign --measured-runtime). Exit 0 only if every check passes on Linux; the Windows path
(terminate, no signal) is a local rehearsal and never a pass.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import procs  # noqa: E402
import run_matrix as RM  # noqa: E402
from run_campaign import run_state  # noqa: E402

JOBS = [("resnet50:global", "configs/integration/resnet50.yaml", False),
        ("vmamba_t:dual", "configs/integration/vmamba_t_dual_gate.yaml", True)]


def command(a, cfg: str, dual: bool) -> list[str]:
    cmd = [sys.executable, "-m", "src.train", "--config", cfg, "--seed", "3", "--epochs", "3", "--dataset", "chaksu",
           "--gpu", "0", "--out", str(Path(a.out) / "runs"), "--num-workers", "2"]
    if a.cache:
        cmd += ["--cache", a.cache]
    if a.profile:
        cmd += ["--profile", a.profile]
    if dual:
        cmd += ["--crop-cache", a.crop_cache]
    return a.train_cmd.split() + cmd[3:] if a.train_cmd else cmd


def history_rows(run: Path) -> int:
    import pandas as pd

    try:
        return len(pd.read_csv(run / "history.csv")) if (run / "history.csv").exists() else 0
    except (OSError, ValueError, pd.errors.EmptyDataError):
        return 0


def check_interrupt(report: dict, key: str, rid: str, run: Path, proc, log, grace: float, torch) -> None:
    r = report["jobs"][key] = {"run_id": rid}
    r["interrupted_mid_run"] = proc.poll() is None and history_rows(run) == 1
    r["group_before_interrupt"] = procs.group_members(proc.pid)
    r["cleanup"] = procs.interrupt(proc, grace)
    log.close()
    r["no_escalation"] = not r["cleanup"]["escalated"]
    r["no_leftover_processes"] = not r["cleanup"]["leftover_before_sweep"] and not r["cleanup"]["leftover_after_sweep"]
    r["state_after_interrupt"] = run_state(run)
    r["recorded_as_interrupted"] = r["state_after_interrupt"] == "interrupted"
    try:
        ck = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        r["checkpoint_epoch"] = ck["state"]["epoch"]
        r["last_pt_usable"] = ck["state"]["epoch"] == 0 and len(ck["history"]) == 1 and not list(run.glob("*.tmp"))
    except Exception as e:  # noqa: BLE001
        r["last_pt_usable"], r["last_pt_error"] = False, repr(e)[:300]


SPAWNED: list[tuple] = []


def _spawn(cmd, env, log):
    proc = procs.spawn(cmd, env, log, REPO)
    SPAWNED.append((proc, log))
    return proc


def main(argv=None) -> int:
    try:
        return _main(argv)
    finally:  # never leave a job of this check running (e.g. after an exception)
        for proc, log in SPAWNED:
            if proc.poll() is None:
                procs.interrupt(proc, 10)
            if log and not log.closed:
                log.close()
        SPAWNED.clear()


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--crop-cache", required=True)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--grace", type=float, default=120.0)
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--train-cmd", default=None, help=argparse.SUPPRESS)  # tests: fake trainer
    a = ap.parse_args(argv)
    import pandas as pd
    import torch

    from src.train import load_config, run_id

    out = Path(a.out)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    gpus = a.gpus.split(",")
    report = {"platform": sys.platform, "signal_path": "SIGINT + process group" if procs.POSIX else "terminate (local)",
              "jobs": {}, "measured": {}}
    started = {}
    for i, (key, cfg, dual) in enumerate(JOBS):
        rid = run_id(load_config(REPO / cfg, {"seed": 3, "epochs": 3, "dataset": "chaksu", "num_workers": 2}))
        run = out / "runs" / rid
        if run.exists():
            raise SystemExit(f"{run} exists; use a fresh --out")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpus[i % len(gpus)], "PYTHONUNBUFFERED": "1"}
        log = open(out / f"{rid}.first.log", "w", encoding="utf-8")
        started[key] = (rid, run, command(a, cfg, dual), env, _spawn(command(a, cfg, dual), env, log), log)
    t0 = time.time()
    todo = list(started)
    while todo:  # interrupt each job as soon as its first epoch checkpoint exists
        for key in list(todo):
            rid, run, cmd, env, proc, log = started[key]
            reached = history_rows(run) >= 1 and (run / "last.pt").exists()
            if not (reached or proc.poll() is not None or time.time() - t0 > a.timeout):
                continue
            todo.remove(key)
            check_interrupt(report, key, rid, run, proc, log, a.grace, torch)
        time.sleep(0.5)
    for key, (rid, run, cmd, env, _p, _l) in started.items():
        r = report["jobs"][key]
        with open(out / f"{rid}.resume.log", "w", encoding="utf-8") as log:
            proc = _spawn(cmd, env, log)
        r["resume_started"] = time.time()
        started[key] = (rid, run, cmd, env, proc, None)
    for key, (rid, run, cmd, env, proc, _l) in started.items():
        r = report["jobs"][key]
        try:
            rc = proc.wait(timeout=a.timeout)
        except Exception:  # noqa: BLE001
            r["cleanup_after_timeout"] = procs.interrupt(proc, 10)
            rc = None
        text = (out / f"{rid}.resume.log").read_text(encoding="utf-8", errors="replace")
        h = pd.read_csv(run / "history.csv") if (run / "history.csv").exists() else pd.DataFrame()
        try:
            complete = RM.completion_status(run) == "complete"
        except RM.StaleCompletion:
            complete = False
        r.update(resume_returncode=rc, resumed_message="resumed" in text, completed_and_verified=complete,
                 epochs=h.epoch.tolist() if len(h) else [], resume_seconds=round(time.time() - r.pop("resume_started"), 1))
        r["contiguous_history"] = r["epochs"] == [0, 1, 2]
        if len(h):
            s = h.seconds.astype(float).tolist()
            report["measured"][key] = {"first": s[0], "steady_max": max(s[1:]) if len(s) > 1 else None,
                                       "seconds": s, "peak_mem_gib": h.peak_mem_gib.max() if "peak_mem_gib" in h else None}
    checks = ("interrupted_mid_run", "no_escalation", "no_leftover_processes", "recorded_as_interrupted",
              "last_pt_usable", "resumed_message", "completed_and_verified", "contiguous_history")
    for r in report["jobs"].values():
        r["passed"] = all(bool(r.get(c)) for c in checks) and r.get("resume_returncode") == 0
    report["passed"] = procs.POSIX and all(r["passed"] for r in report["jobs"].values())
    if not procs.POSIX:
        report["note"] = "local rehearsal without signals or process groups: never a pass"
    (out / "interrupt_check.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    for key, r in report["jobs"].items():
        print(key, "PASS" if r["passed"] else "FAIL", {c: r.get(c) for c in checks}, flush=True)
    print("measured epoch seconds:", json.dumps({k: {x: v[x] for x in ("first", "steady_max")}
                                                 for k, v in report["measured"].items()}), flush=True)
    print("INTERRUPT CHECK", "PASSED" if report["passed"] else "FAILED", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
