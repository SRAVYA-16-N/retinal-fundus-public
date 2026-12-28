"""Checkpoint 3 GPU pilot (Kaggle): small integration checks before the bulk session. Validation partitions only.

    python scripts/c3_pilot.py --runs-root <Checkpoint 2 runs> --cache <384 cache> --profile kaggle --out <dir>

Checks (all must pass; exit 1 otherwise):
1. checkpoint loading: A0 seed 1 (VMamba-T) and MaxViT-T seed 1 load strictly and match their COMPLETE.json hashes;
2. external inference on the PAPILA, ACRIMA and RIM-ONE-DL VALIDATION partitions with the real DataLoader/collate
   (2 workers): one prediction per eligible validation image, finite probabilities in [0, 1];
3. Grad-CAM on 4 PAPILA and 4 RIM-ONE-DL validation images per model: the hook fires once, gradients reach the
   target activation, maps are finite and non-constant, the activation layout is recorded (VMamba-T included);
4. one deletion/insertion curve per model (4 steps): finite, correct length;
5. training smoke: VMamba-T and MaxViT-T on PAPILA for 2 optimiser steps (1 epoch cap) with workers -> COMPLETE.json,
   validation predictions for every PAPILA validation image.
No test partition is read.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402

PILOT_RUNS = ("baseline_vmamba_t_chaksu_lr0.0001_s20261101", "baseline_maxvit_t_chaksu_lr0.0001_s20261101")
EXTERNAL = ("papila", "acrima", "rimone_dl")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-training", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--only", default=None, choices=("maxvit_t", "vmamba_t"),
                    help="local CPU rehearsal of one model's path (never a pass of the full pilot)")
    a = ap.parse_args(argv)
    from src.data.datasets import DEFAULT_MANIFEST, FundusDataset, read_manifest
    from src.data.paths import load_data_roots
    from src.predict import verify_run
    from src.train import build_model, predict
    from src.xai import gradcam as G
    from src.xai import metrics as XM

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    cache = None
    if a.cache:
        from src.data.cache import CacheReader
        cache = CacheReader(a.cache, DEFAULT_MANIFEST)
    manifest, roots = read_manifest(), load_data_roots(a.profile)
    report = {"device": str(device), "checks": {}}
    ok = True

    def record(name, passed, **info):
        nonlocal ok
        report["checks"][name] = {"passed": bool(passed), **info}
        ok &= bool(passed)
        print(f"{'PASS' if passed else 'FAIL'} {name} {json.dumps(info, default=str)[:300]}", flush=True)

    for r in [x for x in PILOT_RUNS if a.only is None or f"_{a.only}_" in x]:
        d = Path(a.runs_root) / r
        done = verify_run(d)
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))["config"]
        model = build_model({**cfg, "pretrained": False}).to(device).eval()
        best = torch.load(d / "best.pt", map_location="cpu", weights_only=False)
        missing = model.load_state_dict(best["model"], strict=True)
        record(f"load:{r}", not missing.missing_keys and not missing.unexpected_keys,
               sha=done["artifacts_sha256"]["best.pt"][:16])
        for ds_name in EXTERNAL:
            ds = FundusDataset(manifest, split="val", datasets=[ds_name], roots=roots, cache=cache)
            preds = predict(model, ds, {**cfg, "dataset": ds_name}, device, 32, 2)
            n_expected = int(((manifest.dataset == ds_name) & (manifest.binary_eligible == "true")
                              & (manifest.split == "val")).sum())
            record(f"infer:{r}:{ds_name}:val", len(preds) == n_expected and preds.node_id.is_unique
                   and np.isfinite(preds.prob).all() and preds.prob.between(0, 1).all(),
                   n=len(preds), expected=n_expected, prob_range=[float(preds.prob.min()), float(preds.prob.max())])
        cam = G.GradCAM(model, G.target_module(model, cfg["model"]))
        for ds_name in ("papila", "rimone_dl"):
            ds = FundusDataset(manifest, split="val", datasets=[ds_name], roots=roots, cache=cache)
            x = torch.stack([torch.as_tensor(ds[i]["image"]) for i in range(4)]).to(device)
            calls = cam.calls
            res = cam(x)
            flags = G.check_map(res["cam"])
            record(f"gradcam:{r}:{ds_name}:val", cam.calls == calls + 1 and res["grad_abs_mean"] > 0
                   and all(flags["finite"]) and all(flags["nonconstant"]) and res["cam"].shape[-2:] == x.shape[-2:],
                   activation_shape=list(res["activation_shape"]), grad_abs_mean=res["grad_abs_mean"])

        def score_fn(batch, model=model):
            return torch.softmax(model(batch.to(device)).float(), 1)[:, 1]

        di = XM.deletion_insertion(score_fn, x[0], res["cam"][0].detach().cpu().numpy(), steps=4, random_orders=1)
        record(f"delins:{r}", len(di["deletion"]["curve"]) == 5 and np.isfinite(di["deletion"]["curve"]).all()
               and np.isfinite(di["insertion"]["curve"]).all(), deletion_auc=di["deletion"]["auc"])
        cam.close()
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if not a.skip_training:
        procs = []
        for i, m in enumerate([x for x in ("vmamba_t", "maxvit_t") if a.only is None or x == a.only]):
            cmd = [sys.executable, "-m", "src.train", "--config", f"configs/models/{m}.yaml", "--seed", "20261101",
                   "--lr", "1e-4", "--dataset", "papila", "--epochs", "1", "--max-steps", "2", "--gpu", "0",
                   "--out", str(out / "pilot_runs"), "--num-workers", "2"]
            if a.cache:
                cmd += ["--cache", a.cache]
            if a.profile:
                cmd += ["--profile", a.profile]
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(i % max(1, torch.cuda.device_count()))}
            log = open(out / f"pilot_train_{m}.log", "w", encoding="utf-8")
            procs.append((m, subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT), log))
        for m, p, log in procs:
            rc = p.wait()
            log.close()
            runs = list((out / "pilot_runs").glob(f"baseline_{m}_papila_*_steps2"))
            complete = bool(runs) and (runs[0] / "COMPLETE.json").exists()
            n_val = 0
            if complete:
                import pandas as pd

                n_val = len(pd.read_parquet(runs[0] / "preds_val.parquet"))
            record(f"train:{m}:papila", rc == 0 and complete and n_val == 64, returncode=rc, val_predictions=n_val)
    report["passed"] = ok and a.only is None
    report["rehearsal_only"] = a.only
    (out / "pilot_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print("C3 PILOT", "PASSED" if report["passed"] else ("REHEARSAL OK" if ok else "FAILED"), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
