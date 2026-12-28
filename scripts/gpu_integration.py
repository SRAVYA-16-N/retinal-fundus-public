"""Checkpoint 2 prerequisite B: GPU integration of the real data -> training path (Kaggle T4 x2).

    python scripts/gpu_integration.py --cache /kaggle/working/cache_384 --reference <reference_items.csv> \
        --out /kaggle/working/integration --profile kaggle

Checks (each recorded as PASS/FAIL in integration_report.json; exit 1 if any fails):
 1. environment: CUDA devices, torch/timm versions, and that numpy/pandas/Pillow/OpenCV/PyYAML load from
    the pinned directory (the versions that produced the Checkpoint 1 reference tensors).
 2. cache_identity: the Kaggle-built cache arrays have the SHA-256 recorded locally
    (configs/cache_reference.json) -> preprocessing bytes identical across environments.
 3. loader_val_reference: real torch DataLoader (collate_torch, num_workers=2, pin_memory) over every
    eligible validation image of the four datasets, moved to CUDA; every tensor hash equals the
    Checkpoint 1 reference; counts, dtypes, ranges, partial final batch, unique node ids.
 4. augmentation_reference: seeded training augmentation of the first 8 training items per dataset
    equals the locally computed hashes (configs/integration_expected.json).
 5. worker_invariance: shuffled, augmented training batches are identical with 0 and 2 workers.
 6. training_jobs: scripts/run_matrix.sh on GPUs 0,1 runs one full Chaksu epoch for each of the six
    baselines plus one ACRIMA epoch of the dual-view gated VMamba (forward, backward, AMP update,
    best/last checkpoints, best.pt reload with identical validation AUC, complete validation
    predictions); per-epoch time and peak memory are recorded for compute planning.
 7. rerun_skips: a second matrix invocation skips every job after verifying artifact hashes.
 8. gpu_resume: a ResNet-50 run is killed after its first epoch checkpoint and relaunched; it must
    resume from last.pt and complete with a contiguous epoch history.
These are integration checks, not results: one epoch at a fixed LR says nothing about model quality.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.data.cache import CacheReader  # noqa: E402
from src.data.datasets import DEFAULT_MANIFEST, FundusDataset, read_manifest  # noqa: E402
from src.data.loader import make_loader, to_device  # noqa: E402
from src.data.paths import load_data_roots  # noqa: E402

DATASETS = ("chaksu", "papila", "acrima", "rimone_dl")
AUG_SEED = 20261101


def tensor_sha(t) -> str:
    a = t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else t
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def check_environment() -> dict:
    import cv2
    import pandas
    import PIL
    import timm
    import yaml

    pkg = os.environ.get("VALPKG", "")
    files = {m.__name__: m.__file__ for m in (np, pandas, PIL, cv2, yaml)}
    norm = lambda x: os.path.normcase(os.path.abspath(x))  # noqa: E731
    outside = {k: v for k, v in files.items() if pkg and not norm(v).startswith(norm(pkg))}
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    ok = torch.cuda.is_available() and len(gpus) >= 1 and not outside and bool(pkg)
    return {"passed": ok, "gpus": gpus, "torch": torch.__version__, "cuda": torch.version.cuda, "timm": timm.__version__,
            "numpy": np.__version__, "opencv": cv2.__version__, "pillow": PIL.__version__, "pandas": pandas.__version__,
            "pinned_dir": pkg, "modules_outside_pinned_dir": outside}


def check_cache(cache: CacheReader) -> dict:
    ref = json.loads((REPO / "configs" / "cache_reference.json").read_text(encoding="utf-8"))
    same = {a: cache.meta["arrays_sha256"][a] == ref["arrays_sha256"][a] for a in ref["arrays_sha256"]}
    return {"passed": all(same.values()) and cache.meta["n"] == ref["n"], "arrays_equal": same, "n": cache.meta["n"]}


def check_loader(m, roots, cache, reference: Path, device) -> dict:
    ref = pd.read_csv(reference, dtype=str).set_index("node_id")
    out = {"per_dataset": {}, "mismatches": [], "batches": 0}
    ok = True
    for d in DATASETS:
        ds = FundusDataset(m, split="val", datasets=[d], roots=roots, cache=cache)
        seen = []
        sizes = []
        for batch in make_loader(ds, batch_size=16, shuffle=False, seed=0, num_workers=2, pin_memory=True):
            b = to_device(batch, device)
            k = len(batch["node_id"])
            sizes.append(k)
            ok &= b["image"].device.type == device.type and b["image"].dtype == torch.float32
            ok &= tuple(b["image"].shape) == (k, 3, 384, 384) and bool(torch.isfinite(b["image"]).all())
            ok &= b["label"].dtype == torch.int64 and set(b["label"].tolist()) <= {0, 1}
            for i, nid in enumerate(batch["node_id"]):
                if tensor_sha(b["image"][i]) != ref.at[nid, "tensor_sha256"]:
                    out["mismatches"].append(nid)
            seen += batch["node_id"]
            out["batches"] += 1
        complete = seen == ds.rows.node_id.tolist()
        ok &= complete
        out["per_dataset"][d] = {"items": len(seen), "selected": len(ds), "complete_in_order": complete,
                                 "last_batch": sizes[-1]}
    out["passed"] = bool(ok and not out["mismatches"])
    return out


def check_augmentation(m, roots, cache) -> dict:
    exp = json.loads((REPO / "configs" / "integration_expected.json").read_text(encoding="utf-8"))
    bad = []
    for d in DATASETS:
        ds = FundusDataset(m, split="train", datasets=[d], roots=roots, cache=cache, train=True, seed=AUG_SEED)
        for i in range(8):
            it = ds[i]
            if tensor_sha(it["image"]) != exp[d][it["node_id"]]:
                bad.append(it["node_id"])
    return {"passed": not bad, "mismatches": bad, "items": 8 * len(DATASETS)}


def check_workers(m, roots, cache) -> dict:
    ds = FundusDataset(m, split="train", datasets=["chaksu"], roots=roots, cache=cache, train=True, seed=AUG_SEED)
    a = [b for _, b in zip(range(4), make_loader(ds, batch_size=8, shuffle=True, seed=AUG_SEED, epoch=3))]
    b = [x for _, x in zip(range(4), make_loader(ds, batch_size=8, shuffle=True, seed=AUG_SEED, epoch=3,
                                                 num_workers=2))]
    same = all(x["node_id"] == y["node_id"] and torch.equal(x["image"], y["image"]) for x, y in zip(a, b))
    return {"passed": same, "batches_compared": len(a)}


def run_matrix(jobs: Path, out: Path, cache: str, profile: str) -> int:
    return subprocess.run(["bash", "scripts/run_matrix.sh", "--jobs", str(jobs), "--gpus", "0,1", "--out", str(out),
                           "--cache", cache, "--profile", profile, "--poll", "2"], cwd=REPO,
                          env={**os.environ, "PYTHON": sys.executable}).returncode


def check_training(out: Path, cache: str, profile: str) -> dict:
    jobs = REPO / "configs" / "matrix" / "integration.txt"
    rc = run_matrix(jobs, out, cache, profile)
    runs = {}
    for d in sorted(p for p in out.iterdir() if p.is_dir() and not p.name.startswith(".")):
        done = d / "COMPLETE.json"
        hist = pd.read_csv(d / "history.csv") if (d / "history.csv").exists() else pd.DataFrame()
        preds = pd.read_parquet(d / "preds_val.parquet") if (d / "preds_val.parquet").exists() else pd.DataFrame()
        runs[d.name] = {"complete": done.exists(), "history": hist.to_dict("records"),
                        "val_predictions": len(preds), "val_pred_unique": bool(preds.node_id.is_unique) if len(preds) else False}
    ok = rc == 0 and len(runs) == 7 and all(r["complete"] and r["val_predictions"] > 0 for r in runs.values())
    rc2 = run_matrix(jobs, out, cache, profile)
    led = [json.loads(l) for l in (out / "ledger.jsonl").read_text().splitlines()]
    skipped = sum(e["event"] == "skipped_complete" for e in led)
    return {"training_jobs": {"passed": ok, "matrix_returncode": rc, "runs": runs},
            "rerun_skips": {"passed": rc2 == 0 and skipped == 7, "skipped": skipped}}


def check_resume(out: Path, cache: str | None, profile: str, dataset: str = "chaksu") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    cfg = REPO / "configs" / "integration" / "resnet50.yaml"
    cmd = [sys.executable, "-m", "src.train", "--config", str(cfg), "--seed", "2", "--epochs", "3", "--gpu", "0",
           "--dataset", dataset, "--out", str(out), "--profile", profile, "--keep-last"]
    if cache:
        cmd += ["--cache", cache]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
    from src.train import load_config, run_id

    rid = run_id(load_config(cfg, {"seed": 2, "epochs": 3, "dataset": dataset}))
    hist = out / rid / "history.csv"
    with open(out / "resume_first.log", "w") as log:
        p = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < 1800:
            if hist.exists() and len(pd.read_csv(hist)) >= 1 and (out / rid / "last.pt").exists():
                break
            if p.poll() is not None:
                break
            time.sleep(2)
        killed = p.poll() is None
        p.kill()
        p.wait()
    second = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
    (out / "resume_second.log").write_text(second.stdout + second.stderr)
    h = pd.read_csv(hist) if hist.exists() else pd.DataFrame()
    resumed = "resumed" in second.stdout
    ok = killed and resumed and second.returncode == 0 and (out / rid / "COMPLETE.json").exists() \
        and h.epoch.tolist() == [0, 1, 2]
    return {"passed": bool(ok), "killed_mid_run": killed, "resumed_message": resumed,
            "returncode": second.returncode, "epochs": h.epoch.tolist() if len(h) else []}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile", default="kaggle")
    ap.add_argument("--device", default="cuda:0", help="cpu only for local rehearsal of the non-training checks")
    ap.add_argument("--skip-training", action="store_true", help="local rehearsal only; never counts as a pass")
    ap.add_argument("--only-resume", default=None, metavar="DATASET",
                    help="local rehearsal: run only the resume check on DATASET without the cache (never a pass)")
    a = ap.parse_args(argv)
    if a.only_resume:
        r = check_resume(Path(a.out) / "resume_runs", None, a.profile, a.only_resume)
        print(json.dumps(r, indent=1))
        return 0 if r["passed"] else 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": os.environ.get("PROJECT_COMMIT")}
    device = torch.device(a.device)
    steps = [("environment", lambda: check_environment())]
    cache = CacheReader(a.cache, DEFAULT_MANIFEST)
    m = read_manifest()
    roots = load_data_roots(a.profile)
    steps += [("cache_identity", lambda: check_cache(cache)),
              ("loader_val_reference", lambda: check_loader(m, roots, cache, Path(a.reference), device)),
              ("augmentation_reference", lambda: check_augmentation(m, roots, cache)),
              ("worker_invariance", lambda: check_workers(m, roots, cache))]
    for name, fn in steps:
        try:
            report[name] = fn()
        except Exception:  # noqa: BLE001
            report[name] = {"passed": False, "error": traceback.format_exc()}
        print(name, "PASS" if report[name]["passed"] else "FAIL", flush=True)
    if a.skip_training:
        report["training_jobs"] = {"passed": False, "skipped": "local rehearsal (--skip-training)"}
        report["gpu_resume"] = {"passed": False, "skipped": "local rehearsal (--skip-training)"}
        report["passed"] = False
        with open(out / "integration_report.json", "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(report, indent=2, default=str) + "\n")
        print("REHEARSAL ONLY (training skipped): not an integration pass", flush=True)
        return 2
    try:
        report.update(check_training(out / "runs", a.cache, a.profile))
    except Exception:  # noqa: BLE001
        report["training_jobs"] = {"passed": False, "error": traceback.format_exc()}
    print("training_jobs", "PASS" if report["training_jobs"]["passed"] else "FAIL", flush=True)
    try:
        report["gpu_resume"] = check_resume(out / "resume_runs", a.cache, a.profile)
    except Exception:  # noqa: BLE001
        report["gpu_resume"] = {"passed": False, "error": traceback.format_exc()}
    print("gpu_resume", "PASS" if report["gpu_resume"]["passed"] else "FAIL", flush=True)
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    checks = [k for k, v in report.items() if isinstance(v, dict) and "passed" in v]
    report["passed"] = all(report[k]["passed"] for k in checks)
    with open(out / "integration_report.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(report, indent=2, default=str) + "\n")
    print("INTEGRATION", "PASSED" if report["passed"] else "FAILED", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
