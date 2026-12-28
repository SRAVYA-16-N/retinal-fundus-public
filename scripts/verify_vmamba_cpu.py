"""Verify that VMamba-T inference on CPU reproduces the research GPU outputs.

    python scripts/verify_vmamba_cpu.py [--scan chunked|reference] [--limit N] [--out PATH]

--scan picks the CPU selective scan (configs/app.yaml vmamba.cpu_scan): VMamba's reference `selective_scan_torch` or
the chunked implementation (src/inference/fast_scan.py). The report goes to
reports/app/vmamba_cpu_equivalence_<torch_reference|torch_chunked>.json, which the app shows under Diagnostics.

Uses Chaksu **validation** only (no test partition is read). For each of the five frozen A0 checkpoints it runs the
app's exact inference path (src.inference.engine: evaluation preprocessing, fp32 on CPU) and compares each image's
probability with the probability saved on Kaggle (CUDA selective-scan + Triton cross-scan kernels, fp16 autocast) in
that run's preds_val.parquet. Reports per-member and ensemble differences, decision agreement at the frozen threshold
and the validation AUC from both paths.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help="first N validation images only")
    ap.add_argument("--scan", choices=("chunked", "reference"), default=None, help="default: configs/app.yaml")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    import torch

    from src.data.datasets import read_manifest
    from src.data.paths import load_data_roots
    from src.inference.config import load_config
    from src.inference.engine import ScreeningEngine
    from src.metrics import roc_auc

    cfg = load_config(env={})
    cfg["model_backend"], cfg["device"] = "vmamba", "cpu"
    if a.scan:
        cfg["vmamba"]["cpu_scan"] = a.scan
    eng = ScreeningEngine(cfg)
    eng.load()
    if not eng.ready:
        print("VMamba could not be loaded:", eng.message)
        return 1
    m = read_manifest()
    val = m[(m.dataset == "chaksu") & (m.split == "val") & (m.binary_eligible == "true")].sort_values("node_id")
    if a.limit:
        val = val.head(a.limit)
    roots = load_data_roots(None)
    saved = {}
    for run in eng.backend.runs:
        p = pd.read_parquet(Path(cfg["checkpoint_root"]) / run / "preds_val.parquet")
        saved[run] = p.set_index("node_id")["prob"]
    from src.inference.engine import read_image

    rows, t0 = [], time.time()
    for k, r in enumerate(val.itertuples(), 1):
        img = read_image(Path(roots.resolve("chaksu", r.relative_path)).read_bytes())
        _, x, fov = eng._preprocess(img, "full")
        with torch.inference_mode():
            cpu = [float(torch.softmax(mm(x).float(), 1)[0, 1]) for mm in eng.members]
        rows.append({"node_id": r.node_id, "label": int(r.label), "fov": fov,
                     **{f"cpu_{i}": v for i, v in enumerate(cpu)},
                     **{f"gpu_{i}": float(saved[run][r.node_id]) for i, run in enumerate(eng.backend.runs)}})
        if k % 10 == 0:
            print(f"{k}/{len(val)} images, {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    n_m = len(eng.backend.runs)
    cpu = df[[f"cpu_{i}" for i in range(n_m)]].to_numpy()
    gpu = df[[f"gpu_{i}" for i in range(n_m)]].to_numpy()
    diff = np.abs(cpu - gpu)
    ens_c, ens_g = cpu.mean(1), gpu.mean(1)
    t = eng.cal.threshold
    y = df.label.to_numpy()
    out = {
        "purpose": "CPU (VMamba PyTorch reference ops, fp32) vs saved GPU research predictions (CUDA kernels, fp16 "
                   "autocast) for the five frozen A0 checkpoints",
        "split": "chaksu validation (no test data read)", "images": int(len(df)),
        "runtime": eng.backend.runtime, "torch": torch.__version__,
        "per_member_max_abs_diff": [float(v) for v in diff.max(0)],
        "per_member_mean_abs_diff": [float(v) for v in diff.mean(0)],
        "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
        "ensemble_max_abs_diff": float(np.abs(ens_c - ens_g).max()),
        "ensemble_mean_abs_diff": float(np.abs(ens_c - ens_g).mean()),
        "threshold_raw": t,
        "decision_agreement": float(np.mean((ens_c >= t) == (ens_g >= t))),
        "decisions_changed": int(np.sum((ens_c >= t) != (ens_g >= t))),
        "val_auc_cpu": roc_auc(y, ens_c) if y.min() != y.max() else None,
        "val_auc_gpu_saved": roc_auc(y, ens_g) if y.min() != y.max() else None,
        "seconds": round(time.time() - t0, 1),
        "date": time.strftime("%Y-%m-%d"),
    }
    from src.inference.engine import equivalence_report_path

    a.out = a.out or str(equivalence_report_path(eng.backend.runtime["selective_scan"]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
