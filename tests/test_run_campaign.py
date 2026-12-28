"""Dependency-aware campaign scheduler with fake trainer/crop builder processes (no GPU, no data)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import make_jobs as MJ  # noqa: E402
import procs  # noqa: E402
import run_campaign as RC  # noqa: E402
import run_matrix as RM  # noqa: E402
from src.data import crops as C  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CHOSEN = {"resnet50": 1e-4, "vit_s16": 1e-4, "convnext_t": 3e-4, "mambaout_t": 1e-4, "maxvit_t": 1e-4, "vmamba_t": 1e-4}

# Fake trainer: same run id rule as src.train (without importing torch); behaviour per run id from a JSON
# file: {"<rid>": {"auc": x, "mode": "ok|diverge|fail|sleep", "sleep": s}}.
FAKE_TRAIN = r'''
import argparse, hashlib, json, os, sys, time, yaml
from pathlib import Path
ap = argparse.ArgumentParser()
for k in ("--config", "--seed", "--gpu", "--out", "--lr", "--cache", "--crop-cache", "--profile", "--num-workers"):
    ap.add_argument(k)
a = ap.parse_args()
c = {"experiment": "baseline", "views": "global", "fusion": None, **yaml.safe_load(open(a.config))}
fusion = f"_{c['fusion']}" if c["views"] == "dual" else ""
view = "" if c["views"] == "global" else f"_{c['views']}"
rid = f"{c['experiment']}_{c['model']}{view}{fusion}_chaksu_lr{float(a.lr):g}_s{a.seed}"
beh = json.loads(Path(os.environ["FAKE_BEHAVIOUR"]).read_text()).get(rid, {})
d = Path(a.out) / rid
d.mkdir(parents=True, exist_ok=True)
(d / "config.json").write_text("{}")
def emit(**event):
    # one complete file per event, published atomically under a unique name: concurrent fake jobs never
    # share a file (appends from several processes to one file can interleave on Windows)
    ev_dir = Path(a.out) / "events"
    ev_dir.mkdir(parents=True, exist_ok=True)
    seq_ns = time.monotonic_ns()
    name = f"{rid}.{os.getpid()}.{event['ev']}.{seq_ns}"
    tmp = ev_dir / f".{name}.tmp"
    tmp.write_text(json.dumps({"rid": rid, "t": time.time(), "seq_ns": seq_ns,
                               "pid": os.getpid(), **event}))
    os.replace(tmp, ev_dir / f"{name}.json")
emit(ev="start", gpu=os.environ["CUDA_VISIBLE_DEVICES"], crop=a.crop_cache, workers=a.num_workers)
try:
    n = beh.get("epochs", 1)
    hist = []
    for e in range(n):
        time.sleep(beh.get("sleep", 0.05) / n)
        hist.append(f"{e},{beh.get('epoch_s', 1.0)}")
        (d / "history.csv").write_text("epoch,seconds\n" + "\n".join(hist) + "\n")
    time.sleep(beh.get("tail", 0.0))
except KeyboardInterrupt:
    (d / "FAILED_1.json").write_text(json.dumps({"error": "KeyboardInterrupt()"}))
    sys.exit(130)
emit(ev="end")
mode = beh.get("mode", "ok")
if mode == "diverge":
    (d / "FAILED_1.json").write_text(json.dumps({"error": "FloatingPointError('non-finite training loss')"}))
    sys.exit(1)
if mode == "fail":
    (d / "FAILED_1.json").write_text(json.dumps({"error": "RuntimeError('CUDA out of memory')"}))
    sys.exit(1)
(d / "best.pt").write_bytes(rid.encode())
(d / "COMPLETE.json").write_text(json.dumps({"best_val_auc": beh.get("auc", 0.9),
    "artifacts_sha256": {"best.pt": hashlib.sha256(rid.encode()).hexdigest()}}))
'''

# Fake crop builder: writes a tiny real crop cache with fixed content (so the reference hash is known).
FAKE_CROPS = r'''
import sys
sys.path.insert(0, {repo!r})
import numpy as np
from pathlib import Path
from src.data import crops as C
out = Path(sys.argv[sys.argv.index("--out") + 1])
C._write_cache(out, ["chaksu:a", "chaksu:b"], [np.full((C.OUT_SIZE, C.OUT_SIZE, 3), v, np.uint8) for v in (1, 2)],
               [{{"source": "predicted"}}, {{"source": "predicted"}}],
               {{"oracle": False, "rule": "rule", "r": 0.18, "localizer_sha256": "L", "centres_sha256": {{"c": "x"}}}})
'''


def rid(cfg: str, seed: int, lr: float) -> str:
    return RM.job_run_id([cfg, str(seed), "--lr", f"{lr:g}"])


def base_rid(m: str, seed: int) -> str:
    return rid(f"configs/models/{m}.yaml", seed, CHOSEN[m])


def a3_rid(seed: int, lr: float) -> str:
    return rid("configs/models/a3.yaml", seed, lr)


@pytest.fixture()
def env(tmp_path: Path, monkeypatch):
    (tmp_path / "fake_train.py").write_text(FAKE_TRAIN, encoding="utf-8")
    (tmp_path / "fake_crops.py").write_text(FAKE_CROPS.format(repo=str(REPO)), encoding="utf-8")
    ref = tmp_path / "refcache"
    exec(compile(FAKE_CROPS.format(repo=str(REPO)).replace('sys.argv[sys.argv.index("--out") + 1]', repr(str(ref))),
                 "fake", "exec"), {})
    meta = json.loads((ref / "meta.json").read_text())
    (tmp_path / "crop_reference.json").write_text(json.dumps({k: meta[k] for k in (
        "n", "local_sha256", "crop_info_sha256", "localizer_sha256", "centres_sha256", "r", "oracle")}))
    grid = {"chosen": {m: {"chosen_lr": v} for m, v in CHOSEN.items()}}
    (tmp_path / "lr_grid.json").write_text(json.dumps(grid))
    # campaign-1 reuse root: the six selected S[0] grid runs, complete
    reuse = tmp_path / "campaign1"
    s0_auc = {"resnet50": 0.93, "vit_s16": 0.91, "convnext_t": 0.94, "mambaout_t": 0.92, "maxvit_t": 0.945, "vmamba_t": 0.94}
    import hashlib

    for m, auc in s0_auc.items():
        d = reuse / base_rid(m, MJ.SEEDS[0])
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}")
        (d / "best.pt").write_bytes(b"w")
        (d / "COMPLETE.json").write_text(json.dumps({"best_val_auc": auc, "artifacts_sha256": {
            "best.pt": hashlib.sha256(b"w").hexdigest()}}))
    behaviour = tmp_path / "behaviour.json"
    behaviour.write_text("{}")
    monkeypatch.setenv("FAKE_BEHAVIOUR", str(behaviour))
    return tmp_path


def run(tmp: Path, out="runs", extra=(), reuse=("campaign1",), exception=True, gpus="0,1") -> int:
    args = ["--out", str(tmp / out), "--gpus", gpus, "--crop-cache", str(tmp / out / "crops"),
            "--localizer", str(tmp), "--crop-reference", str(tmp / "crop_reference.json"),
            "--lr-grid", str(tmp / "lr_grid.json"), "--num-workers", "2", "--poll", "0.02", "--grace", "5",
            "--train-cmd", f"{sys.executable} {tmp / 'fake_train.py'}",
            "--crop-cmd", f"{sys.executable} {tmp / 'fake_crops.py'}"]
    for r in reuse:
        args += ["--reuse", str(tmp / r)]
    if exception:
        args.append("--a3-grid-divergence-exception")
    return RC.main(args + list(extra))


def behave(tmp: Path, mapping: dict) -> None:
    (tmp / "behaviour.json").write_text(json.dumps(mapping))


def events(tmp: Path, out="runs") -> list[dict]:
    """All fake-job events, ordered by the cross-process monotonic clock; end wins exact ties."""
    d = tmp / out / "events"
    evs = [json.loads(p.read_text()) for p in d.glob("*.json")] if d.exists() else []
    return sorted(evs, key=lambda e: (e["seq_ns"], e["ev"], e["rid"], e["pid"]))


def starts(tmp: Path, out="runs") -> list[dict]:
    return [e for e in events(tmp, out) if e["ev"] == "start"]


def test_full_session_a_plan_gates_and_reuse(env) -> None:
    tmp = env
    aucs = {base_rid("convnext_t", s): 0.95 for s in MJ.SEEDS[1:3]}
    aucs.update({base_rid("mambaout_t", s): 0.97 for s in MJ.SEEDS[1:3]})  # MambaOut-T is in the pool: best mean
    aucs.update({base_rid("maxvit_t", s): 0.90 for s in MJ.SEEDS[1:3]})
    aucs.update({a3_rid(MJ.SEEDS[0], 1e-4): 0.93, a3_rid(MJ.SEEDS[0], 3e-4): 0.96, a3_rid(MJ.SEEDS[0], 1e-3): 0.80})
    behave(tmp, {k: {"auc": v} for k, v in aucs.items()})
    assert run(tmp) == 0
    st = starts(tmp)
    rids = [e["rid"] for e in st]
    assert len(rids) == len(set(rids)) == 35  # every remaining run exactly once; no S[0] retraining
    assert not {base_rid(m, MJ.SEEDS[0]) for m in MJ.BASELINES} & set(rids)
    assert a3_rid(MJ.SEEDS[0], 3e-4) in rids and a3_rid(MJ.SEEDS[1], 3e-4) in rids  # A3 seeds at chosen LR
    assert {rid(f"configs/models/{x}.yaml", s, 3e-4) for x in ("a1", "a2", "c1", "c2") for s in MJ.SEEDS[:3]} <= set(rids)
    assert {base_rid("mambaout_t", s) for s in MJ.SEEDS[3:5]} <= set(rids)
    assert not {base_rid(m, s) for m in ("convnext_t", "maxvit_t") for s in MJ.SEEDS[3:5]} & set(rids)
    assert {base_rid("vmamba_t", s) for s in MJ.SEEDS[3:5]} <= set(rids)
    # GPU pinning, bounded concurrency, workers, crop cache only for local/dual-view jobs
    assert {e["gpu"] for e in st} == {"0", "1"} and {e["workers"] for e in st} == {"2"}
    pts = sorted((e["seq_ns"], 1 if e["ev"] == "start" else -1) for e in events(tmp))
    level = peak = 0
    for _, d in pts:
        level += d
        peak = max(peak, level)
    assert peak <= 2
    for e in st:
        assert (e["crop"] is not None) == ("ablation_" in e["rid"])
    sel = json.loads((tmp / "runs" / "selections" / "best_non_state_space.json").read_text())
    assert sel["best_non_state_space"] == "mambaout_t" and sel["validation_only"]
    assert sel["pool"] == ["resnet50", "vit_s16", "convnext_t", "maxvit_t", "mambaout_t"]
    assert json.loads((tmp / "runs" / "selections" / "a3_lr.json").read_text())["chosen_lr"] == 3e-4
    # A3 jobs start only after the crop gate opened
    led = [json.loads(l) for l in (tmp / "runs" / "ledger.jsonl").read_text().splitlines()]
    t_open = next(e["time"] for e in led if e.get("event") == "gate_open" and e.get("gate") == "crops")
    assert all(e["time"] >= t_open for e in led if e.get("event") == "start" and "ablation_" in e["run_id"])
    # rerun: everything verified complete -> nothing relaunched
    assert run(tmp) == 0 and len(starts(tmp)) == 35


def test_diverged_a3_cell_does_not_block_but_other_failures_do(env) -> None:
    tmp = env
    behave(tmp, {a3_rid(MJ.SEEDS[0], 1e-3): {"mode": "diverge"}, a3_rid(MJ.SEEDS[0], 1e-4): {"auc": 0.95},
                 base_rid("resnet50", MJ.SEEDS[2]): {"mode": "fail"}})
    assert run(tmp) == 1  # the ResNet-50 failure blocks the best-non-state-space gate
    rids = {e["rid"] for e in starts(tmp)}
    assert a3_rid(MJ.SEEDS[1], 1e-4) in rids  # A3 gate opened despite the diverged 1e-3 cell
    summ = json.loads((tmp / "runs" / "campaign_summary.json").read_text())
    assert summ["gates"]["best_non_state_space"]["status"] == "blocked" and summ["gates"]["a3_lr"]["status"] == "open"
    assert summ["jobs"][base_rid("resnet50", MJ.SEEDS[2])]["state"] == "failed"
    assert not any(base_rid(m, s) in rids for m in MJ.NON_STATE_SPACE for s in MJ.SEEDS[3:5])
    assert summ["counts"]["complete"] == 35 - 1 - 1 - 2  # minus failed, diverged and the two gated runs
    # a later session does not relaunch the failed or diverged runs automatically
    n = len(starts(tmp))
    assert run(tmp) == 1 and len(starts(tmp)) == n


def test_soft_deadline_defers_and_next_session_resumes(env) -> None:
    tmp = env
    est = json.loads((REPO / "configs/campaigns/session_a_estimates.json").read_text())["conservative_seconds"]
    est = {k: (100 if k in ("resnet50:global", "vit_s16:global") else 10_000) for k in est}
    (tmp / "est.json").write_text(json.dumps({"conservative_seconds": est}))
    # only jobs whose conservative duration fits before the soft deadline start: ResNet-50 and ViT-S/16
    assert run(tmp, extra=["--soft-deadline", str(time.time() + 5_000), "--estimates", str(tmp / "est.json")]) == 3
    first = {e["rid"] for e in starts(tmp)}
    assert first == {base_rid(m, s) for m in ("resnet50", "vit_s16") for s in MJ.SEEDS[1:3]}
    summ = json.loads((tmp / "runs" / "campaign_summary.json").read_text())
    assert summ["counts"].get("deferred", 0) > 0
    # session 2: the first session's outputs are a reuse root; deferred work runs, completed work is skipped
    assert run(tmp, out="runs2", reuse=("campaign1", "runs")) == 0
    second = {e["rid"] for e in starts(tmp, "runs2")}
    assert not first & second and len(first) + len(second) == 35


def test_hard_deadline_interrupts_and_resume_copies_the_run(env) -> None:
    tmp = env
    slow = base_rid("maxvit_t", MJ.SEEDS[1])
    behave(tmp, {slow: {"sleep": 60}})
    t0 = time.time()
    assert run(tmp, extra=["--soft-deadline", str(t0 + 3600), "--hard-deadline", str(t0 + 4)]) == 3
    assert time.time() - t0 < 50
    summ = json.loads((tmp / "runs" / "campaign_summary.json").read_text())
    assert summ["jobs"][slow]["state"] == "interrupted"
    behave(tmp, {})
    assert run(tmp, out="runs2", reuse=("campaign1", "runs")) == 0
    led = [json.loads(l) for l in (tmp / "runs2" / "ledger.jsonl").read_text().splitlines()]
    assert any(e.get("event") == "resume_copied" and e["run_id"] == slow for e in led)


def test_crop_cache_mismatch_blocks_only_crop_dependent_work(env) -> None:
    tmp = env
    ref = json.loads((tmp / "crop_reference.json").read_text())
    ref["local_sha256"] = "0" * 64
    (tmp / "crop_reference.json").write_text(json.dumps(ref))
    assert run(tmp) == 1
    rids = {e["rid"] for e in starts(tmp)}
    assert rids and not any("ablation_" in r for r in rids)
    assert len(rids) == 12 + 2 + 2  # baseline seeds, VMamba S[3:5], best non-state-space S[3:5]


def test_a3_divergence_blocks_without_the_explicit_exception_and_amp_skip_abort_always_blocks(env) -> None:
    tmp = env
    behave(tmp, {a3_rid(MJ.SEEDS[0], 1e-3): {"mode": "diverge"}})
    assert run(tmp, exception=False) == 1
    summ = json.loads((tmp / "runs" / "campaign_summary.json").read_text())
    assert summ["gates"]["a3_lr"]["status"] == "blocked"
    assert not any("ablation_a1" in r for r in {e["rid"] for e in starts(tmp)})
    # the consecutive-AMP-skip abort is a different FloatingPointError: never "diverged"
    d = tmp / "x"
    d.mkdir()
    (d / "config.json").write_text("{}")
    (d / "FAILED_1.json").write_text(json.dumps({"error": "FloatingPointError('26 consecutive AMP-skipped steps')"}))
    assert RC.run_state(d) == "failed"
    (d / "FAILED_2.json").write_text(json.dumps({"error": RC.DIVERGED_ERROR}))
    assert RC.run_state(d) == "diverged"


def test_measured_runtime_raises_estimates_and_defers_with_projection(env) -> None:
    tmp = env
    est = {k: 10_000 for k in json.loads((REPO / "configs/campaigns/session_a_estimates.json").read_text())[
        "conservative_seconds"]}
    est["resnet50:global"] = 100
    (tmp / "est.json").write_text(json.dumps({"conservative_seconds": est}))
    # the first ResNet-50 job reports 100 s epochs while running -> 30 x 1.15 x 100 + 150 = 3600 s
    first = base_rid("resnet50", MJ.SEEDS[1])
    behave(tmp, {first: {"epochs": 2, "sleep": 1.0, "epoch_s": 100.0, "tail": 1.0}})
    rc = run(tmp, gpus="0", extra=["--soft-deadline", str(time.time() + 2000), "--estimates", str(tmp / "est.json")])
    assert rc == 3
    assert [e["rid"] for e in starts(tmp)] == [first]  # the second ResNet-50 seed no longer fits: deferred
    led = [json.loads(l) for l in (tmp / "runs" / "ledger.jsonl").read_text().splitlines()]
    chk = [e for e in led if e.get("event") == "runtime_check" and e["key"] == "resnet50:global"]
    assert chk and chk[-1]["estimate_after_s"] == pytest.approx(3600.0)
    proj = [e for e in led if e.get("event") == "runtime_projection"]
    assert proj and proj[-1]["continuation_likely"]
    summ = json.loads((tmp / "runs" / "campaign_summary.json").read_text())
    assert summ["jobs"][base_rid("resnet50", MJ.SEEDS[2])]["state"] == "deferred"
    assert summ["measured_runtime"]["resnet50:global"]["steady_max"] == 100.0


def test_a3_gate_blocks_when_no_selectable_cell_remains(env) -> None:
    tmp = env
    behave(tmp, {a3_rid(MJ.SEEDS[0], g): {"mode": "diverge"} for g in MJ.GRID})
    assert run(tmp) == 1  # exception enabled, but every cell diverged: nothing selectable
    summ = json.loads((tmp / "runs" / "campaign_summary.json").read_text())
    assert summ["gates"]["a3_lr"] == {"status": "blocked", "reason": "every cell diverged"}
    rids = {e["rid"] for e in starts(tmp)}
    assert not any(x in r for r in rids for x in ("ablation_a1", "ablation_a2", "ablation_c1", "ablation_c2"))
    assert not any(a3_rid(s, g) in rids for s in MJ.SEEDS[1:] for g in MJ.GRID)
    assert all(summ["jobs"][a3_rid(MJ.SEEDS[0], g)]["state"] == "diverged" for g in MJ.GRID)  # kept, not hidden


def test_scheduler_failure_reaps_running_jobs_and_releases_files(env, monkeypatch) -> None:
    import shutil

    tmp = env
    behave(tmp, {base_rid(m, s): {"sleep": 60} for m in MJ.BASELINES for s in MJ.SEEDS[1:3]})
    real = RC.Campaign.summary
    calls = {"n": 0}

    def failing_summary(self):
        calls["n"] += 1
        # fail like the observed replace error, once both jobs have really started (their start events exist)
        if len(self.running) == 2 and len(starts(tmp)) == 2:
            raise PermissionError(13, "simulated summary failure")
        return real(self)

    monkeypatch.setattr(RC.Campaign, "summary", failing_summary)
    with pytest.raises(PermissionError, match="simulated"):
        run(tmp)
    led = [json.loads(l) for l in (tmp / "runs" / "ledger.jsonl").read_text().splitlines()]
    # launched process (on Windows a venv launcher) and the job's own interpreter process
    pids = [e["pid"] for e in led if e.get("event") == "start"] + [e["pid"] for e in starts(tmp)]
    assert len(pids) == 4, pids
    assert procs.wait_gone(pids, timeout=15) == [], "scheduler left job processes running"
    led = [json.loads(l) for l in (tmp / "runs" / "ledger.jsonl").read_text().splitlines()]
    assert sum(e.get("event") == "aborted_runner_cleanup" for e in led) >= 1
    assert not list((tmp / "runs" / ".locks").glob("*.lock"))
    shutil.rmtree(tmp / "runs")  # every log/file handle was released
