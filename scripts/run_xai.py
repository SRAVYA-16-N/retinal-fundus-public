"""Grad-CAM and quantitative saliency metrics on test partitions (Checkpoint 3; settings in the execution plan §6).

    python scripts/run_xai.py --final --selection configs/test_access/checkpoint3_xai.yaml --runs-root <runs> \
        --log-root <dir holding final_log.txt> --out <dir> --cache <384 cache> --profile kaggle [--runs a b ...]

- Refuses without --final and a frozen selection; logs one access entry (purpose, runs, datasets) before reading any
  image. Datasets and deletion/insertion runs come from the selection (`xai_datasets`, `delins_runs`); `--runs` may
  restrict the runs processed by this process (e.g. one subset per GPU), never extend them.
- Masks in the 384 model frame: Chaksu and RIM-ONE-DL from the preprocessing cache (their reference masks);
  PAPILA from each expert's contour rasterised at native resolution (src/data/papila_contours.py, approved D4) and
  passed through the same deterministic geometry as the image (resize_stage); the recomputed image geometry must
  equal the dataset item's geometry. ACRIMA has no masks and is not part of anatomical evaluation.
- Every checkpoint is verified against its COMPLETE.json hash before use.
Outputs (suffix = --tag, one per process): xai_metrics_<tag>.csv (one row per run x image), delins_<tag>.jsonl (one line
per run x image), cams/<run>__<dataset>.npz (low-resolution maps + probabilities), xai_meta_<tag>.json.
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
import torch  # noqa: E402

SEED = 20261018


def load_items(dataset: str, split: str, manifest, roots, cache) -> list[dict]:
    """Normalised images, labels and 384-frame region masks for one test cohort."""
    from src.data.datasets import FundusDataset, _read_rgb
    from src.data.transforms import resize_stage

    ds = FundusDataset(manifest, split=split, datasets=[dataset], roots=roots, cache=cache, load_masks=True)
    rows = manifest.set_index("node_id")
    items = []
    for i in range(len(ds)):
        it = ds[i]
        masks = {}
        if dataset in ("chaksu", "rimone_dl"):
            for k in ("od", "oc"):
                if not it["mask_present"][k]:
                    raise ValueError(f"{it['node_id']}: reference {k} mask missing")
                masks[k] = it["masks"][k]
        elif dataset == "papila":
            from src.data import papila_contours as PC

            row = rows.loc[it["node_id"]].copy()
            row["node_id"] = it["node_id"]
            image = _read_rgb(roots.resolve("papila", row["relative_path"]))
            native = {f"{s}_{e}": m for e, d in PC.expert_masks(row, roots, image.shape[:2]).items() for s, m in d.items()}
            _img, framed, g = resize_stage(image, native, fov_type=row["fov_type"], size=it["image"].shape[-1])
            if g.as_dict() != it["geometry"]:
                raise ValueError(f"{it['node_id']}: contour geometry differs from the image geometry")
            masks = {k: (v > 0).astype(np.uint8) for k, v in framed.items()}
        items.append({"node_id": it["node_id"], "label": int(it["label"]), "camera": it.get("camera", ""),
                      "x": torch.as_tensor(it["image"]), "masks": masks})
    return items


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--selection", required=True)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--log-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--split", default="test", choices=("test",))
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--random-orders", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--tag", default="all", help="output file suffix for this process (one per GPU)")
    a = ap.parse_args(argv)
    from src.data.datasets import DEFAULT_MANIFEST, read_manifest
    from src.data.paths import load_data_roots
    from src.predict import TestLockError, log_test_access, verify_run
    from src.train import build_model, sha256_file, sha256_lf
    from src.xai import gradcam as G
    from src.xai import metrics as XM

    if not a.final:
        raise TestLockError("XAI on test partitions requires --final and a frozen --selection")
    from src.predict import load_selection

    sel = load_selection(Path(a.selection))
    runs = list(sel["runs"])
    if a.runs:
        extra = set(a.runs) - set(runs)
        if extra:
            raise TestLockError(f"runs not in the frozen selection: {sorted(extra)}")
        runs = [r for r in runs if r in a.runs]
    datasets = list(sel["xai_datasets"])
    delins = set(sel.get("delins_runs", [])) & set(runs)
    root = Path(a.runs_root)
    dones = {r: verify_run(root / r) for r in runs}  # checkpoint hashes before any test read
    log_test_access(Path(a.log_root), Path(a.selection), sel["purpose"], runs, xai_datasets=datasets,
                    delins_runs=sorted(delins))
    device = torch.device(f"cuda:{a.gpu}") if torch.cuda.is_available() else torch.device("cpu")
    cache = None
    if a.cache:
        from src.data.cache import CacheReader
        cache = CacheReader(a.cache, DEFAULT_MANIFEST)
    manifest, roots = read_manifest(), load_data_roots(a.profile)
    out = Path(a.out)
    (out / "cams").mkdir(parents=True, exist_ok=True)
    cohorts = {d: load_items(d, a.split, manifest, roots, cache) for d in datasets}
    rows, checks = [], {}
    t_start = time.time()
    for r in runs:
        cfg = json.loads((root / r / "config.json").read_text(encoding="utf-8"))["config"]
        if cfg["views"] != "global":
            raise TestLockError(f"{r}: XAI is defined here for single-view runs only")
        model = build_model({**cfg, "pretrained": False}).to(device).eval()
        best = torch.load(root / r / "best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(best["model"], strict=True)
        cam = G.GradCAM(model, G.target_module(model, cfg["model"]))

        def score_fn(batch, model=model):
            probs = [torch.softmax(model(batch[i:i + 32].to(device)).float(), 1)[:, 1] for i in range(0, len(batch), 32)]
            return torch.cat(probs)

        for d, items in cohorts.items():
            lows, probs, ids, labels = [], [], [], []
            for b in range(0, len(items), a.batch):
                chunk = items[b:b + a.batch]
                res = cam(torch.stack([it["x"] for it in chunk]).to(device))
                flags = G.check_map(res["cam"])
                cams = res["cam"].detach().cpu().numpy()
                for j, it in enumerate(chunk):
                    rec = {"run": r, "model": cfg["model"], "seed": cfg["seed"], "dataset": d, "node_id": it["node_id"],
                           "label": it["label"], "camera": it["camera"], "prob": float(res["prob"][j]),
                           "map_finite": flags["finite"][j], "map_nonconstant": flags["nonconstant"][j],
                           "grad_abs_mean": res["grad_abs_mean"]}
                    for k, m in it["masks"].items():
                        for mk, mv in XM.region_metrics(cams[j], m).items():
                            rec[f"{k}_{mk}"] = mv
                    rows.append(rec)
                    if r in delins:
                        di = XM.deletion_insertion(score_fn, it["x"].to(device), cams[j], a.steps, a.random_orders,
                                                   seed=SEED + b + j)
                        with open(out / f"delins_{a.tag}.jsonl", "a", encoding="utf-8") as f:
                            f.write(json.dumps({"run": r, "dataset": d, "node_id": it["node_id"], "label": it["label"],
                                                **di}) + "\n")
                lows.append(res["cam_lowres"].detach().cpu().numpy().astype(np.float16))
                probs += res["prob"].tolist()
                ids += [it["node_id"] for it in chunk]
                labels += [it["label"] for it in chunk]
            np.savez_compressed(out / "cams" / f"{r}__{d}.npz", node_id=np.array(ids), cam_lowres=np.concatenate(lows),
                                prob=np.array(probs), label=np.array(labels))
            checks[f"{r}__{d}"] = {"activation_shape": list(res["activation_shape"]), "n": len(items)}
            print(f"{time.strftime('%H:%M:%S')} {r} {d}: {len(items)} maps", flush=True)
        cam.close()
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(out / f"xai_metrics_{a.tag}.csv", index=False)
    meta = {"selection": str(a.selection), "selection_sha256": sha256_lf(Path(a.selection)), "runs": runs,
            "checkpoint_sha256": {r: dones[r]["artifacts_sha256"]["best.pt"] for r in runs},
            "datasets": datasets, "delins_runs": sorted(delins), "steps": a.steps, "random_orders": a.random_orders,
            "seed": SEED, "class_index": G.GLAUCOMA, "checks": checks,
            "all_maps_finite": bool(df.map_finite.all()), "all_maps_nonconstant": bool(df.map_nonconstant.all()),
            "seconds": round(time.time() - t_start, 1), "device": str(device),
            "manifest_sha256_lf": sha256_lf(DEFAULT_MANIFEST)}
    (out / f"xai_meta_{a.tag}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ("all_maps_finite", "all_maps_nonconstant", "seconds")}), flush=True)
    return 0 if meta["all_maps_finite"] else 1


if __name__ == "__main__":
    sys.exit(main())
