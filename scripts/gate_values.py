"""Gate values of gated dual-view checkpoints on Chaksu VALIDATION images (never test).

    python scripts/gate_values.py --runs-root <dir> --runs <run_id> [<run_id> ...] --crop-cache <dir> \
        [--cache <dir>] [--device cpu|cuda] --out reports/gate_values.json

For each run: load best.pt, run the validation set through the model and collect the per-channel gate
g = sigmoid(W [f_global ; f_local] + b) (src/models/dual_view.py `last_gate`). g -> 1 weights the global
view, g -> 0 the local (optic-disc) view. Reported: gate_summary (mean, SD, per-image mean range, fraction
of channels > 0.5) overall and by label, and that the predictions reproduce preds_val.parquet.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--crop-cache", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import pandas as pd

    from src.data.crops import CropCacheReader
    from src.data.datasets import read_manifest
    from src.data.loader import make_loader, to_device
    from src.data.paths import load_data_roots
    from src.models.dual_view import gate_summary
    from src.train import build_model, forward, make_datasets

    device = torch.device(a.device)
    crops = CropCacheReader(a.crop_cache)
    cache = None
    if a.cache:
        from src.data.cache import CacheReader
        from src.data.datasets import DEFAULT_MANIFEST
        cache = CacheReader(a.cache, DEFAULT_MANIFEST)
    manifest, roots = read_manifest(), load_data_roots(a.profile)
    out = {"split": "val", "note": "validation images only; g -> 1 favours the global view", "runs": {}}
    for rid in a.runs:
        d = Path(a.runs_root) / rid
        cfg = json.loads((d / "config.json").read_text())["config"]
        if cfg["views"] != "dual" or cfg.get("fusion") != "gate":
            raise SystemExit(f"{rid}: not a gated dual-view run")
        model = build_model({**cfg, "pretrained": False}).to(device).eval()
        model.load_state_dict(torch.load(d / "best.pt", map_location="cpu", weights_only=False)["model"], strict=True)
        _, val = make_datasets(cfg, manifest, roots, cache, crops)
        gates, probs, ids, labels = [], [], [], []
        with torch.no_grad():
            for batch in make_loader(val, batch_size=16, shuffle=False, seed=cfg["seed"], num_workers=0):
                b = to_device(batch, device)
                logits = forward(model, b, "dual").float()
                gates.append(model.last_gate.float().cpu())
                probs.append(torch.softmax(logits, 1)[:, 1].cpu())
                ids += list(batch["node_id"])
                labels.append(torch.as_tensor(batch["label"]))
        g, p, y = torch.cat(gates), torch.cat(probs).numpy(), torch.cat(labels).numpy()
        ref = pd.read_parquet(d / "preds_val.parquet").set_index("node_id").loc[ids, "prob"].to_numpy()
        out["runs"][rid] = {"model": cfg["model"], "seed": cfg["seed"], "overall": gate_summary(g),
                            "label_0": gate_summary(g[y == 0]), "label_1": gate_summary(g[y == 1]),
                            "reproduces_preds_val_max_abs_diff": float(np.abs(p - ref).max())}
        print(rid, json.dumps(out["runs"][rid]["overall"]), "max |dp|", out["runs"][rid]["reproduces_preds_val_max_abs_diff"],
              flush=True)
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
