"""Run a list of training jobs across GPUs: one independent single-GPU process per device.

    bash scripts/run_matrix.sh --jobs configs/matrix/<list>.txt --gpus 0,1 --out runs \
        [--cache DIR] [--crop-cache DIR] [--profile kaggle] [--dry-run]

Job list: one job per line, `<config.yaml> <seed> [--lr X] [--epochs N] [--max-steps N]`; `#` comments;
forward-slash (repo-relative) paths.
Two GPUs running two independent jobs is NOT distributed training: each job sees exactly one device
(CUDA_VISIBLE_DEVICES=<gpu>, `--gpu 0` inside).

Guarantees:
- Bounded concurrency: at most one job per listed GPU.
- No duplicate launch: an exclusive lock file `<out>/.locks/<run_id>.lock` (O_EXCL) per running job.
  A lock left by a dead process of an earlier session is reported in the ledger and replaced.
- Skip only validated completions: COMPLETE.json present AND every artifact hash it records
  recomputes. A COMPLETE.json whose artifacts are missing or changed is a hard error (stale marker),
  never silently skipped or retrained.
- Interrupted runs (last.pt, no COMPLETE.json) are relaunched; src.train resumes them.
- Failures propagate: the runner exits non-zero if any job failed, after the others finish.
- Ledger: `<out>/ledger.jsonl` (append-only) records queued/skipped/start/end events with run id,
  GPU, host, hardware, return code and duration. Per-job stdout/stderr: `<out>/<run_id>/train.log`.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import procs  # noqa: E402


class StaleCompletion(RuntimeError):
    pass


def parse_jobs(path: Path) -> list[list[str]]:
    jobs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            if "\\" in line:
                raise SystemExit(f"{path}: use forward slashes in job lists (got {line!r})")
            jobs.append(shlex.split(line))
    if not jobs:
        raise SystemExit(f"{path}: no jobs")
    return jobs


def job_run_id(tokens: list[str]) -> str:
    from src.train import load_config, run_id

    config, seed, rest = tokens[0], int(tokens[1]), tokens[2:]
    over = {"seed": seed, "dataset": "chaksu"}  # same default as `python -m src.train --dataset`
    i = 0
    while i < len(rest):
        key = rest[i].lstrip("-").replace("-", "_")
        over[key] = {"lr": float, "epochs": int, "max_steps": int, "dataset": str}[key](rest[i + 1])
        i += 2
    return run_id(load_config(Path(config), over))


def completion_status(run_dir: Path) -> str:
    """'complete' (verified), 'incomplete', or raises StaleCompletion."""
    import hashlib

    done = run_dir / "COMPLETE.json"
    if not done.exists():
        return "incomplete"
    rec = json.loads(done.read_text(encoding="utf-8"))
    for name, digest in rec.get("artifacts_sha256", {}).items():
        p = run_dir / name
        if not p.exists():
            raise StaleCompletion(f"{run_dir.name}: COMPLETE.json lists missing artifact {name}")
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h != digest:
            raise StaleCompletion(f"{run_dir.name}: artifact {name} changed after completion")
    if not rec.get("artifacts_sha256"):
        raise StaleCompletion(f"{run_dir.name}: COMPLETE.json records no artifacts")
    return "complete"


def ledger(out: Path, event: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "ledger.jsonl", "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "host": socket.gethostname(), **event}) + "\n")


def _pid_alive(pid: int) -> bool:
    return procs.pid_alive(pid)  # never signals the process (os.kill(pid, 0) is CTRL_C_EVENT on Windows)


def abort_running(out: Path, running: dict) -> None:
    """Stop and reap jobs still running when the runner exits abnormally; close logs, release locks."""
    for rid, (proc, gpu, lock, log, _t0) in list(running.items()):
        rec = procs.interrupt(proc, grace=10)
        log.close()
        lock.unlink(missing_ok=True)
        ledger(out, {"event": "aborted_runner_cleanup", "run_id": rid, "gpu": gpu, "returncode": proc.returncode,
                     "cleanup": rec})
        del running[rid]


def acquire_lock(out: Path, rid: str) -> Path:
    locks = out / ".locks"
    locks.mkdir(parents=True, exist_ok=True)
    lock = locks / f"{rid}.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        info = json.loads(lock.read_text(encoding="utf-8") or "{}")
        if info.get("host") == socket.gethostname() and _pid_alive(int(info.get("pid", -1))):
            raise RuntimeError(f"{rid} is already running (pid {info['pid']})")
        ledger(out, {"event": "stale_lock_replaced", "run_id": rid, "lock": info})
        lock.unlink()
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w") as f:
        json.dump({"pid": os.getpid(), "host": socket.gethostname(), "time": time.time()}, f)
    return lock


def hardware() -> dict:
    hw = {"platform": platform.platform(), "cpus": os.cpu_count()}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20)
        hw["gpus"] = q.stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        hw["gpus"] = []
    return hw


def run(args) -> int:
    out = Path(args.out)
    jobs = parse_jobs(Path(args.jobs))
    gpus = [g for g in args.gpus.split(",") if g != ""]
    extra = []
    for flag in ("cache", "crop_cache", "profile", "num_workers"):
        v = getattr(args, flag)
        if v is not None:
            extra += [f"--{flag.replace('_', '-')}", str(v)]
    queue, seen = [], set()
    for tokens in jobs:
        rid = job_run_id(tokens)
        if rid in seen:
            raise SystemExit(f"duplicate job in list: {rid}")
        seen.add(rid)
        status = completion_status(out / rid)  # raises on stale completion markers
        if status == "complete":
            ledger(out, {"event": "skipped_complete", "run_id": rid})
            continue
        queue.append((rid, tokens))
        ledger(out, {"event": "queued", "run_id": rid, "tokens": tokens})
    print(f"{len(queue)} job(s) to run on GPU(s) {gpus}; {len(jobs) - len(queue)} verified complete", flush=True)
    if args.dry_run:
        for rid, tokens in queue:
            print("would run:", rid, tokens)
        return 0
    hw = hardware()
    running: dict[str, tuple] = {}
    failures = []
    free = list(gpus)
    try:
        while queue or running:
            while queue and free:
                rid, tokens = queue.pop(0)
                gpu = free.pop(0)
                lock = acquire_lock(out, rid)
                (out / rid).mkdir(parents=True, exist_ok=True)
                cmd = [sys.executable, "-m", "src.train", "--config", tokens[0], "--seed", tokens[1], *tokens[2:],
                       "--gpu", "0", "--out", str(out), *extra]
                cmd = args.train_cmd.split() + cmd[3:] if args.train_cmd else cmd
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "PYTHONUNBUFFERED": "1"}
                log = open(out / rid / "train.log", "a", encoding="utf-8")
                proc = procs.spawn(cmd, env, log, REPO)
                running[rid] = (proc, gpu, lock, log, time.time())
                ledger(out, {"event": "start", "run_id": rid, "gpu": gpu, "pid": proc.pid, "cmd": cmd, "hardware": hw})
            time.sleep(args.poll)
            for rid, (proc, gpu, lock, log, t0) in list(running.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                log.close()
                lock.unlink(missing_ok=True)
                free.append(gpu)
                del running[rid]
                status = "failed"
                if rc == 0:
                    try:
                        status = completion_status(out / rid)
                    except StaleCompletion as e:
                        status = f"stale: {e}"
                ok = rc == 0 and status == "complete"
                ledger(out, {"event": "end", "run_id": rid, "gpu": gpu, "returncode": rc, "status": status,
                             "seconds": round(time.time() - t0, 1)})
                if not ok:
                    failures.append(rid)
                print(f"{rid}: {'OK' if ok else 'FAILED'} (rc={rc}, {status})", flush=True)
    finally:  # an exception in the runner itself must not orphan its jobs or leave files open
        abort_running(out, running)
    if failures:
        print(f"{len(failures)} job(s) failed: {failures}", flush=True)
        return 1
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--out", default=str(REPO / "runs"))
    ap.add_argument("--cache", default=None)
    ap.add_argument("--crop-cache", default=None)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--poll", type=float, default=5.0)
    ap.add_argument("--train-cmd", default=None, help=argparse.SUPPRESS)  # tests: replace `python -m src.train`
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
