"""Dependency-aware training campaign: one independent job per GPU, dynamic next-job scheduling,
validation-only selection gates, a measured-runtime check, a deadline guard and resume across sessions.

    python scripts/run_campaign.py --plan session_a --lr-grid reports/lr_grid.json --out runs \
        --reuse <campaign-1 runs> [--reuse <earlier session runs> ...] --gpus 0,1 --cache DIR \
        --crop-cache DIR --localizer DIR --profile kaggle --num-workers 2 \
        [--measured-runtime interrupt_check.json] [--a3-grid-divergence-exception] \
        [--soft-deadline UNIX --hard-deadline UNIX] [--dry-run]

Plan `session_a` (reports/checkpoint2_execution_plan.md sections 6 and 12; seeds S = make_jobs.SEEDS):
- static: the six baselines at their validation-chosen LR with S[1], S[2]; VMamba-T S[3], S[4] (its LR is
  already chosen); the A3 LR grid {1e-4, 3e-4, 1e-3} with S[0] once the crop cache is ready.
- gate `crops`: predicted Chaksu train/val disc crops built from the approved localizer, centres and rule;
  the arrays must equal configs/crop_reference.json (built locally from the same inputs).
- gate `best_non_state_space`: when every baseline without a state-space layer (make_jobs.NON_STATE_SPACE:
  ResNet-50, ViT-S/16, ConvNeXt-T, MaxViT-T, MambaOut-T; pool defined by architecture before any
  three-seed result) has S[0:3] complete -> highest mean validation AUC, tie -> fewer parameters
  (approved) -> that model with S[3], S[4].
- gate `a3_lr`: when every A3 grid cell has a disposition -> LR by validation AUC, tie -> lower LR ->
  A3 S[1:5] and A1, A2, C1, C2 with S[0:3] at that LR. A grid cell whose latest failure record is exactly
  the non-finite-loss abort (report_lr_grid.DIVERGED_ERROR) is "diverged". It is treated as not
  selectable and non-blocking ONLY with --a3-grid-divergence-exception (the proposed extension of the
  approved baseline-grid rule); without the flag it blocks the gate like any other failure.
S[0] runs are reused, never retrained: the selected baseline grid runs (same config, seed, budget) and the
A3 grid run at the chosen LR. Every selection reads validation results only and is written with its
inputs to `<out>/selections/<gate>.json`.

Run states: complete (COMPLETE.json whose artifact hashes verify; a stale marker is a hard error),
diverged (latest FAILED record == DIVERGED_ERROR), failed (any other FAILED record, including the
consecutive-AMP-skip abort), interrupted (latest FAILED record = KeyboardInterrupt/SystemExit, e.g. the
deadline guard), incomplete (last.pt or config only), absent. Complete runs are skipped;
interrupted/incomplete/absent runs are (re)launched and `src.train` resumes them from last.pt (a run found
only in a --reuse root is first copied into --out). Diverged and failed runs are never relaunched
automatically: they stop their dependent gate and the campaign exits non-zero; independent jobs continue.

Runtime check: per (model, views) the scheduler reads each running job's history.csv after every epoch
(and, at start, --measured-runtime from scripts/interrupt_check.py). The conservative duration used by
the deadline guard becomes max(static estimate, 30 x 1.15 x max steady epoch + first-epoch excess + 150 s);
it only ever increases. Every revision logs a `runtime_projection` (worst-case remaining work per GPU vs
time left before the soft deadline, including not-yet-released gated jobs) and warns when a continuation
session is likely.

Deadline guard: a job is started only if now + its conservative duration <= the soft deadline; at the
hard deadline running jobs get SIGINT (src.train records an interruption and keeps the last epoch
checkpoint), then SIGKILL of the job's process group after --grace seconds (scripts/procs.py). Deferred
and interrupted jobs are resumed by running the same command in a later session with this session's
outputs as an extra --reuse.

Exit code: 0 everything done; 1 any failure, divergence (outside an excepted A3 grid cell) or blocked
gate; 3 only deadline-deferred/interrupted work remains. `<out>/campaign_summary.json` is rewritten after
every event; `<out>/ledger.jsonl` is append-only (shared format with scripts/run_matrix.py).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import make_jobs as MJ  # noqa: E402
import procs  # noqa: E402
import run_matrix as RM  # noqa: E402
from report_lr_grid import DIVERGED_ERROR  # noqa: E402

DUAL_CONFIGS = {"a1": "configs/models/a1.yaml", "a2": "configs/models/a2.yaml", "a3": "configs/models/a3.yaml",
                "c1": "configs/models/c1.yaml", "c2": "configs/models/c2.yaml"}
# jobs released by the A3 gate, as (model:views) keys, for the runtime projection before the gate opens
A3_RELEASE = ["vmamba_t:dual"] * 7 + ["vmamba_t:local", "convnext_t:dual", "mambaout_t:dual"] * 3
EPOCHS_MAX, MARGIN, OVERHEAD_S = 30, 1.15, 150.0


@dataclass
class Job:
    tokens: list[str]
    priority: int
    requires: frozenset = frozenset()
    rid: str = ""
    key: str = ""
    estimate: float = 0.0
    state: str = "pending"  # pending|running|complete|diverged|failed|interrupted|deferred|blocked
    info: dict = field(default_factory=dict)

    @property
    def views(self) -> str:
        return self.key.split(":")[1]

    @property
    def a3_grid(self) -> bool:
        return self.tokens[0] == DUAL_CONFIGS["a3"] and int(self.tokens[1]) == MJ.SEEDS[0]


def config_of(tokens: list[str]) -> dict:
    from src.train import load_config

    over = {"seed": int(tokens[1]), "dataset": "chaksu"}
    if "--lr" in tokens:
        over["lr"] = float(tokens[tokens.index("--lr") + 1])
    return load_config(Path(tokens[0]), over)


def make_job(tokens: list[str], priority: int, requires=()) -> Job:
    cfg = config_of(tokens)
    return Job(tokens=tokens, priority=priority, requires=frozenset(requires), rid=RM.job_run_id(tokens),
               key=f"{cfg['model']}:{cfg['views']}")


def run_state(run_dir: Path) -> str:
    if not run_dir.exists() or not (run_dir / "config.json").exists():
        return "absent"
    if RM.completion_status(run_dir) == "complete":  # raises StaleCompletion on a stale marker
        return "complete"
    failed = sorted(run_dir.glob("FAILED_*.json"))
    if failed:
        err = json.loads(failed[-1].read_text(encoding="utf-8")).get("error", "")
        if err == DIVERGED_ERROR:
            return "diverged"
        if err.startswith(("KeyboardInterrupt", "SystemExit")):
            return "interrupted"
        return "failed"
    return "incomplete"


def measured_estimate(m: dict) -> float:
    steady = m.get("steady_max") or m["first"]
    return EPOCHS_MAX * MARGIN * steady + max(0.0, m["first"] - steady) + OVERHEAD_S


class Campaign:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out)
        self.reuse = [Path(r) for r in (a.reuse or [])]
        self.static = json.loads(Path(a.estimates).read_text())["conservative_seconds"] if a.estimates else {}
        self.measured: dict[str, dict] = {}
        self.jobs: dict[str, Job] = {}
        self.gates: dict[str, dict] = {g: {"status": "pending"} for g in ("crops", "best_non_state_space", "a3_lr")}
        self.lr = MJ._chosen(Path(a.lr_grid))
        self.running: dict[str, tuple] = {}
        self.prep = None
        self.t_start = time.time()
        self._complete: set[str] = set()  # verified completions are immutable; avoid re-hashing every poll
        self._hist_rows: dict[str, int] = {}
        self.gpus = [g for g in a.gpus.split(",") if g != ""]
        self.projection: dict = {}
        if a.measured_runtime:
            for key, m in json.loads(Path(a.measured_runtime).read_text())["measured"].items():
                self.observe_key(key, m, source=f"{a.measured_runtime}")

    # ------------------------------------------------------------ locating runs
    def locate(self, rid: str) -> Path:
        own = self.out / rid
        if own.exists():
            return own
        for root in self.reuse:
            if (root / rid).exists():
                return root / rid
        return own

    def state_of(self, rid: str) -> str:
        if rid in self._complete:
            return "complete"
        if rid in self.jobs and self.jobs[rid].state in ("running", "failed", "diverged", "interrupted"):
            return self.jobs[rid].state
        st = run_state(self.locate(rid))
        if st == "complete":
            self._complete.add(rid)
        return st

    def ledger(self, **event) -> None:
        RM.ledger(self.out, event)

    # ------------------------------------------------------------ runtime estimates
    def estimate(self, key: str) -> float:
        static = float(self.static.get(key, max(self.static.values()) if self.static else 0.0))
        return max(static, measured_estimate(self.measured[key])) if key in self.measured else static

    def observe_key(self, key: str, m: dict, source: str) -> None:
        old = self.measured.get(key, {"first": 0.0, "steady_max": 0.0})
        new = {"first": max(old["first"], m["first"]), "steady_max": max(old.get("steady_max") or 0.0,
                                                                        m.get("steady_max") or 0.0)}
        if new == old:
            return
        before = self.estimate(key)
        self.measured[key] = new
        after = self.estimate(key)
        for j in self.jobs.values():
            if j.key == key and j.state == "pending":
                j.estimate = after
        self.ledger(event="runtime_check", key=key, measured=new, source=source, static_s=self.static.get(key),
                    estimate_before_s=before, estimate_after_s=after)
        if after > before:
            print(f"RUNTIME CHECK {key}: measured {new}; conservative duration {before:.0f} -> {after:.0f} s "
                  f"(source {source})", flush=True)
        self.project()

    def observe_running(self) -> None:
        import pandas as pd

        for rid in self.running:
            h = self.out / rid / "history.csv"
            try:
                rows = pd.read_csv(h) if h.exists() else None
            except (OSError, ValueError, pd.errors.EmptyDataError):
                continue
            if rows is None or not len(rows) or self._hist_rows.get(rid) == len(rows) or "seconds" not in rows:
                continue
            self._hist_rows[rid] = len(rows)
            s = rows.seconds.astype(float).tolist()
            self.observe_key(self.jobs[rid].key, {"first": s[0], "steady_max": max(s[1:]) if len(s) > 1 else None},
                             source=rid)

    def project(self) -> None:
        now = time.time()
        work = sum(j.estimate for j in self.jobs.values() if j.state == "pending")
        for rid, (_p, _g, _l, _log, t0) in self.running.items():
            work += max(0.0, self.jobs[rid].estimate - (now - t0))
        if self.gates["a3_lr"]["status"] == "pending":
            work += sum(self.estimate(k) for k in A3_RELEASE)
        if self.gates["best_non_state_space"]["status"] == "pending":
            work += 2 * max(self.estimate(f"{m}:global") for m in MJ.NON_STATE_SPACE)
        per_gpu = work / max(1, len(self.gpus))
        left = (self.a.soft_deadline - now) if self.a.soft_deadline else None
        self.projection = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "worst_case_remaining_gpu_h": round(work / 3600, 2),
                           "worst_case_wall_h": round(per_gpu / 3600, 2),
                           "time_left_before_soft_deadline_h": round(left / 3600, 2) if left is not None else None,
                           "continuation_likely": bool(left is not None and per_gpu > left)}
        self.ledger(event="runtime_projection", **self.projection)
        if self.projection["continuation_likely"]:
            print(f"RUNTIME PROJECTION: worst case {per_gpu / 3600:.2f} h of work per GPU > {left / 3600:.2f} h left; "
                  "the deadline guard will defer the rest to a continuation session", flush=True)

    # ------------------------------------------------------------ plan
    def add(self, job: Job) -> None:
        if job.rid in self.jobs:
            raise SystemExit(f"duplicate job in plan: {job.rid}")
        job.estimate = self.estimate(job.key)
        st = run_state(self.locate(job.rid))
        self.jobs[job.rid] = job
        if st == "complete":
            job.state = "complete"
            job.info["skipped"] = str(self.locate(job.rid))
            self.ledger(event="skipped_complete", run_id=job.rid, location=str(self.locate(job.rid)))
        elif st in ("diverged", "failed"):
            job.state = st
            job.info["not_relaunched"] = f"{st} in {self.locate(job.rid)}"
            self.ledger(event="terminal_not_relaunched", run_id=job.rid, state=st, location=str(self.locate(job.rid)))
        else:
            self.ledger(event="queued", run_id=job.rid, tokens=job.tokens, requires=sorted(job.requires),
                        prior_state=st)

    def static_plan(self) -> None:
        S = MJ.SEEDS
        prio = {m: (1 if m in MJ.NON_STATE_SPACE else 2) for m in MJ.BASELINES}  # gate inputs first
        for m in MJ.BASELINES:
            for s in S[1:3]:
                self.add(make_job([f"configs/models/{m}.yaml", str(s), "--lr", f"{self.lr[m]:g}"], prio[m]))
        for s in S[3:5]:
            self.add(make_job(["configs/models/vmamba_t.yaml", str(s), "--lr", f"{self.lr['vmamba_t']:g}"], 2))
        for g in MJ.GRID:
            self.add(make_job([DUAL_CONFIGS["a3"], str(S[0]), "--lr", f"{g:g}"], 0, ("crops",)))

    # ------------------------------------------------------------ gates
    def baseline_rid(self, m: str, s: int) -> str:
        return RM.job_run_id([f"configs/models/{m}.yaml", str(s), "--lr", f"{self.lr[m]:g}"])

    def gate_best_non_state_space(self) -> None:
        gate = "best_non_state_space"
        rids = {(m, s): self.baseline_rid(m, s) for m in MJ.NON_STATE_SPACE for s in MJ.SEEDS[:3]}
        states = {k: self.state_of(r) for k, r in rids.items()}
        bad = {rids[k]: v for k, v in states.items() if v in ("failed", "diverged")}
        if bad:
            return self.block(gate, f"three-seed runs not complete: {bad}; needs a decision")
        if any(v != "complete" for v in states.values()):
            return
        inputs, means = [], {}
        for m in MJ.NON_STATE_SPACE:
            aucs = []
            for s in MJ.SEEDS[:3]:
                d = self.locate(rids[(m, s)])
                done = json.loads((d / "COMPLETE.json").read_text())
                aucs.append(done["best_val_auc"])
                inputs.append({"run_id": d.name, "best_val_auc": done["best_val_auc"], "location": str(d),
                               "best_pt_sha256": done["artifacts_sha256"]["best.pt"]})
            means[m] = sum(aucs) / len(aucs)
        best = sorted(MJ.NON_STATE_SPACE, key=lambda m: (-means[m], MJ.PARAMS_M[m]))[0]
        self.open(gate, {"rule": "highest mean validation AUC over S[0:3]; tie -> fewer parameters",
                         "pool": MJ.NON_STATE_SPACE, "pool_definition": "baselines without a state-space layer "
                         "(defined 2026-10-16 before any three-seed result)", "mean_val_auc": means,
                         "params_m": MJ.PARAMS_M, "best_non_state_space": best, "inputs": inputs})
        for s in MJ.SEEDS[3:5]:
            self.add(make_job([f"configs/models/{best}.yaml", str(s), "--lr", f"{self.lr[best]:g}"], 4))

    def gate_a3_lr(self) -> None:
        import pandas as pd
        from report_lr_grid import choose

        rows = []
        for g in MJ.GRID:
            rid = RM.job_run_id([DUAL_CONFIGS["a3"], str(MJ.SEEDS[0]), "--lr", f"{g:g}"])
            st = self.state_of(rid)
            if st not in ("complete", "diverged", "failed"):
                return
            if st == "diverged" and not self.a.a3_grid_divergence_exception:
                st = "failed"  # the divergence exception is not enabled for the A3 grid: blocking
            row = {"model": "vmamba_t", "lr": g, "status": st, "run_id": rid, "best_val_auc": None}
            if st == "complete":
                d = self.locate(rid)
                done = json.loads((d / "COMPLETE.json").read_text())
                row.update(best_val_auc=done["best_val_auc"], location=str(d),
                           best_pt_sha256=done["artifacts_sha256"]["best.pt"])
            rows.append(row)
        c = choose(pd.DataFrame(rows))["vmamba_t"]
        if c["chosen_lr"] is None:
            return self.block("a3_lr", c["reason"])
        lr = c["chosen_lr"]
        self.open("a3_lr", {"rule": "highest best-checkpoint validation AUC; tie -> lower LR",
                            "divergence_exception": bool(self.a.a3_grid_divergence_exception),
                            "diverged_error": DIVERGED_ERROR, "chosen_lr": lr, "choice": c, "inputs": rows})
        S = MJ.SEEDS
        for s in S[1:5]:
            self.add(make_job([DUAL_CONFIGS["a3"], str(s), "--lr", f"{lr:g}"], 3, ("crops",)))
        for x, p in (("a2", 3), ("a1", 4), ("c1", 4), ("c2", 4)):
            for s in S[:3]:
                self.add(make_job([DUAL_CONFIGS[x], str(s), "--lr", f"{lr:g}"], p, ("crops",)))

    def open(self, gate: str, record: dict) -> None:
        self.gates[gate] = {"status": "open"}
        rec = {"gate": gate, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "validation_only": True, **record}
        (self.out / "selections").mkdir(parents=True, exist_ok=True)
        (self.out / "selections" / f"{gate}.json").write_text(json.dumps(rec, indent=2, default=str) + "\n",
                                                              encoding="utf-8")
        self.ledger(event="gate_open", gate=gate, record=rec)
        print(f"GATE {gate}: open {json.dumps({k: v for k, v in record.items() if k != 'inputs'}, default=str)}",
              flush=True)
        self.project()

    def block(self, gate: str, reason: str) -> None:
        self.gates[gate] = {"status": "blocked", "reason": reason}
        self.ledger(event="gate_blocked", gate=gate, reason=reason)
        print(f"GATE {gate}: BLOCKED ({reason})", flush=True)

    def evaluate_gates(self) -> None:
        if self.gates["best_non_state_space"]["status"] == "pending":
            self.gate_best_non_state_space()
        if self.gates["a3_lr"]["status"] == "pending":
            self.gate_a3_lr()

    # ------------------------------------------------------------ crops (CPU preparation)
    def crop_reference_ok(self) -> tuple[bool, str]:
        from src.data.crops import CropCacheReader, StaleCropCache

        ref = json.loads(Path(self.a.crop_reference).read_text())
        try:
            reader = CropCacheReader(self.a.crop_cache, expected={k: ref[k] for k in (
                "n", "local_sha256", "crop_info_sha256", "localizer_sha256", "centres_sha256", "r", "oracle")})
        except (StaleCropCache, FileNotFoundError, KeyError) as e:
            return False, repr(e)
        return True, f"{reader.meta['n']} crops, local.npy {reader.meta['local_sha256'][:12]}"

    def start_crops(self) -> None:
        if (Path(self.a.crop_cache) / "meta.json").exists():
            ok, msg = self.crop_reference_ok()
            return self.open("crops", {"existing": True, "check": msg}) if ok else self.block("crops", msg)
        loc = Path(self.a.localizer)
        cmd = [sys.executable, "-m", "src.data.crops", "build", "--centres", str(loc / "centres_train.csv"),
               str(loc / "centres_val.csv"), "--ratio", str(REPO / "configs" / "disc_ratio.json"),
               "--localizer", str(loc / "best.pt"), "--out", str(self.a.crop_cache)]
        if self.a.profile:
            cmd += ["--profile", self.a.profile]
        cmd = self.a.crop_cmd.split() + cmd[3:] if self.a.crop_cmd else cmd
        log = open(self.out / "crops_build.log", "a", encoding="utf-8")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"}
        self.prep = (procs.spawn(cmd, env, log, REPO), log, time.time())
        self.ledger(event="prep_start", task="crops", cmd=cmd)

    def poll_crops(self) -> None:
        if not self.prep:
            return
        proc, log, t0 = self.prep
        rc = proc.poll()
        if rc is None:
            return
        log.close()
        self.prep = None
        ok, msg = self.crop_reference_ok() if rc == 0 else (False, f"crop build exit {rc}; see crops_build.log")
        self.ledger(event="prep_end", task="crops", returncode=rc, ok=ok, check=msg, seconds=round(time.time() - t0, 1))
        self.open("crops", {"built_seconds": round(time.time() - t0, 1), "check": msg}) if ok else self.block("crops", msg)

    # ------------------------------------------------------------ scheduling
    def ready(self) -> list[Job]:
        out = []
        for j in self.jobs.values():
            if j.state != "pending":
                continue
            if any(self.gates[g]["status"] == "blocked" for g in j.requires):
                j.state, j.info["blocked_by"] = "blocked", sorted(j.requires)
                self.ledger(event="blocked", run_id=j.rid, requires=sorted(j.requires))
                continue
            if all(self.gates[g]["status"] == "open" for g in j.requires):
                out.append(j)
        return sorted(out, key=lambda j: (j.priority, -j.estimate, j.rid))

    def launch(self, j: Job, gpu: str) -> None:
        src = self.locate(j.rid)
        if src.parent != self.out and src.exists():
            shutil.copytree(src, self.out / j.rid)
            self.ledger(event="resume_copied", run_id=j.rid, source=str(src))
        lock = RM.acquire_lock(self.out, j.rid)
        (self.out / j.rid).mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "src.train", "--config", j.tokens[0], "--seed", j.tokens[1], *j.tokens[2:],
               "--gpu", "0", "--out", str(self.out)]
        for flag in ("cache", "profile", "num_workers"):
            v = getattr(self.a, flag)
            if v is not None:
                cmd += [f"--{flag.replace('_', '-')}", str(v)]
        if j.views != "global":
            cmd += ["--crop-cache", str(self.a.crop_cache)]
        cmd = self.a.train_cmd.split() + cmd[3:] if self.a.train_cmd else cmd
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "PYTHONUNBUFFERED": "1"}
        log = open(self.out / j.rid / "train.log", "a", encoding="utf-8")
        proc = procs.spawn(cmd, env, log, REPO)
        self.running[j.rid] = (proc, gpu, lock, log, time.time())
        j.state = "running"
        self.ledger(event="start", run_id=j.rid, gpu=gpu, pid=proc.pid, cmd=cmd, estimate_s=j.estimate)
        print(f"{time.strftime('%H:%M:%S')} start {j.rid} on GPU {gpu} (conservative {j.estimate:.0f} s)", flush=True)

    def reap(self, cleanup: dict | None = None) -> list[str]:
        freed = []
        for rid, (proc, gpu, lock, log, t0) in list(self.running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            log.close()
            lock.unlink(missing_ok=True)
            del self.running[rid]
            freed.append(gpu)
            j = self.jobs[rid]
            leftovers = procs.group_members(proc.pid) if procs.POSIX else []
            if leftovers:  # e.g. DataLoader workers outliving their job: sweep and record
                j.info["leftover_processes"] = procs.finish_interrupt(proc, 0)
            st = run_state(self.out / rid)
            if rc == 0 and st != "complete":
                st = "failed"
            if st in ("absent", "incomplete"):  # no completion and no failure record
                st = "interrupted" if cleanup and rid in cleanup else "failed"  # only our own interrupt resumes
            j.state = st
            j.info["seconds"] = round(time.time() - t0, 1)
            if cleanup and rid in cleanup:
                j.info["interrupt"] = cleanup[rid]
            self.ledger(event="end", run_id=rid, gpu=gpu, returncode=rc, status=j.state, seconds=j.info["seconds"],
                        **({"leftover_processes": j.info["leftover_processes"]} if leftovers else {}))
            print(f"{time.strftime('%H:%M:%S')} {rid}: {j.state.upper()} (rc={rc}, {j.info['seconds']} s)", flush=True)
        return freed

    def interrupt_all(self) -> None:
        for rid, (proc, *_rest) in self.running.items():
            self.ledger(event="deadline_interrupt", run_id=rid)
            procs.send_interrupt(proc)
        records = {rid: procs.finish_interrupt(proc, self.a.grace) for rid, (proc, *_r) in self.running.items()}
        self.ledger(event="deadline_interrupt_done", records=records)
        self.reap(records)

    def summary(self) -> dict:
        s = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "elapsed_s": round(time.time() - self.t_start, 1),
             "gates": self.gates, "measured_runtime": self.measured, "projection": self.projection,
             "counts": {}, "jobs": {}}
        for j in self.jobs.values():
            s["counts"][j.state] = s["counts"].get(j.state, 0) + 1
            s["jobs"][j.rid] = {"state": j.state, "priority": j.priority, "estimate_s": round(j.estimate), **j.info}
        self.out.mkdir(parents=True, exist_ok=True)
        tmp = self.out / "campaign_summary.json.tmp"
        tmp.write_text(json.dumps(s, indent=2, default=str) + "\n", encoding="utf-8")
        retries = procs.replace_with_retry(tmp, self.out / "campaign_summary.json")
        if retries:
            self.ledger(event="summary_replace_retried", retries=retries)
        return s

    def abort(self) -> None:
        """Runner failure: stop and reap every running job and the crop build; close logs; release locks."""
        if self.prep:
            rec = procs.interrupt(self.prep[0], 10)
            self.prep[1].close()
            self.ledger(event="aborted_runner_cleanup", task="crops", cleanup=rec)
            self.prep = None
        for rid, (proc, gpu, lock, log, _t0) in list(self.running.items()):
            rec = procs.interrupt(proc, 10)
            log.close()
            lock.unlink(missing_ok=True)
            self.ledger(event="aborted_runner_cleanup", run_id=rid, gpu=gpu, returncode=proc.returncode, cleanup=rec)
            del self.running[rid]

    def run(self) -> int:
        try:
            return self._run()
        finally:  # an exception in the scheduler itself must not orphan jobs or leave files open
            self.abort()

    def _run(self) -> int:
        self.out.mkdir(parents=True, exist_ok=True)
        self.static_plan()
        if self.a.dry_run:
            self.evaluate_gates()
            self.project()
            for j in sorted(self.jobs.values(), key=lambda j: (j.priority, -j.estimate)):
                print(f"{j.state:10s} p{j.priority} {j.estimate:6.0f}s requires={sorted(j.requires)} {j.rid}")
            print("gates:", json.dumps(self.gates))
            print("projection:", json.dumps(self.projection))
            return 0
        self.start_crops()
        self.project()
        free = list(self.gpus)
        while True:
            self.poll_crops()
            self.evaluate_gates()
            self.observe_running()
            now = time.time()
            past_hard = bool(self.a.hard_deadline) and now >= self.a.hard_deadline
            if past_hard and (self.running or self.prep):
                if self.prep:
                    procs.interrupt(self.prep[0], 10)
                    self.poll_crops()
                self.interrupt_all()
                free = list(self.gpus)
            for j in self.ready():
                if not free:
                    break
                if past_hard:
                    j.info.setdefault("deferred", "hard deadline")
                    continue
                if self.a.soft_deadline and now + j.estimate > self.a.soft_deadline:
                    if j.info.get("deferred") is None:
                        j.info["deferred"] = "soft deadline"
                        self.ledger(event="deferred_deadline", run_id=j.rid, estimate_s=j.estimate)
                    continue
                self.launch(j, free.pop(0))
            self.summary()
            waiting = [j for j in self.jobs.values() if j.state == "pending"]
            launchable = [j for j in self.ready() if not j.info.get("deferred")]
            if not self.running and not self.prep and not launchable:
                for j in waiting:  # their gates are open (blocked ones were marked in ready()): deadline
                    j.state = "deferred"
                break
            time.sleep(self.a.poll)
            free += self.reap()
        s = self.summary()
        print(json.dumps({"counts": s["counts"], "gates": s["gates"], "projection": s["projection"]}, indent=1),
              flush=True)
        bad = [r for r, j in self.jobs.items() if j.state in ("failed", "blocked")
               or (j.state == "diverged" and not (j.a3_grid and self.a.a3_grid_divergence_exception))]
        bad += [g for g, v in self.gates.items() if v["status"] == "blocked"]
        if bad:
            print(f"FAILED/BLOCKED: {bad}", flush=True)
            return 1
        if any(j.state in ("deferred", "interrupted", "pending") for j in self.jobs.values()) or any(
                v["status"] == "pending" for v in self.gates.values()):
            print("deadline: work remains; resume with this session's outputs as --reuse", flush=True)
            return 3
        return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", choices=("session_a",), default="session_a")
    ap.add_argument("--lr-grid", default=str(REPO / "reports" / "lr_grid.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--reuse", action="append", default=[])
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--crop-cache", required=True)
    ap.add_argument("--crop-reference", default=str(REPO / "configs" / "crop_reference.json"))
    ap.add_argument("--localizer", required=True, help="dir with best.pt, centres_train.csv, centres_val.csv")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--estimates", default=str(REPO / "configs" / "campaigns" / "session_a_estimates.json"))
    ap.add_argument("--measured-runtime", default=None, help="interrupt_check.json with measured epoch times")
    ap.add_argument("--a3-grid-divergence-exception", action="store_true",
                    help="treat an exactly non-finite-loss A3 grid cell as not selectable and non-blocking "
                         "(only after this extension is approved)")
    ap.add_argument("--soft-deadline", type=float, default=None)
    ap.add_argument("--hard-deadline", type=float, default=None)
    ap.add_argument("--grace", type=float, default=120.0)
    ap.add_argument("--poll", type=float, default=5.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--train-cmd", default=None, help=argparse.SUPPRESS)  # tests: replace `python -m src.train`
    ap.add_argument("--crop-cmd", default=None, help=argparse.SUPPRESS)  # tests: replace `python -m src.data.crops`
    return Campaign(ap.parse_args(argv)).run()


if __name__ == "__main__":
    sys.exit(main())
