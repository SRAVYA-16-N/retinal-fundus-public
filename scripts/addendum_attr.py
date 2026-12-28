"""Addendum attribution runs (pre-registered addendum, post-hoc to the original protocol).

Phase 1 (selection, validation only):
    python scripts/addendum_attr.py --split val --runs-root <frozen runs> --out <dir> [--cache <384 cache>] \
        [--profile kaggle] [--shard 0 --num-shards 2] [--models vmamba_t resnet50 ...] [--methods ...]
Phase 3 (single test evaluation, only with the frozen addendum selection):
    python scripts/addendum_attr.py --split test --final --selection configs/test_access/addendum.yaml \
        --log-root <dir> --datasets chaksu papila acrima rimone_dl ...

Definitions: src/addendum/attribution.py. A0 = the five VMamba-T seeds of configs/final_model.yaml (ensemble scoring,
seed-averaged Grad-CAM); baselines = their seed-1 run. Every checkpoint is hash-verified (COMPLETE.json) first.
Output: <out>/<split>/<model>__<dataset>__s<shard>.jsonl (one line per image x method; resumable) and
<out>/<split>/maps_<model>__<dataset>__s<shard>.npz (48 x 48 pooled maps for figures).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

SEED = 20261024
BASELINES = ("resnet50", "convnext_t", "vit_s16", "maxvit_t", "mambaout_t")


def stable_int(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], "little")


def build(cfg: dict, device: torch.device):
    """The training builder on CUDA; on CPU VMamba-T uses the inference runtime (src/inference/vmamba_runtime)."""
    if cfg["model"] == "vmamba_t" and device.type != "cuda":
        from src.inference.config import load_config
        from src.inference.vmamba_runtime import build_model, load_runtime

        ic = load_config(env={})
        return build_model(load_runtime(ic["vmamba"]["source_root"], device, "chunked"))
    from src.train import build_model

    return build_model({**cfg, "pretrained": False})


def load_run(root: Path, run: str, device):
    from src.predict import verify_run

    verify_run(root / run)
    cfg = json.loads((root / run / "config.json").read_text(encoding="utf-8"))["config"]
    if cfg["views"] != "global":
        raise ValueError(f"{run}: single-view runs only")
    m = build(cfg, device)
    m.load_state_dict(torch.load(root / run / "best.pt", map_location="cpu", weights_only=False)["model"], strict=True)
    return m.to(device).eval(), cfg["model"]


def random_model(model_name: str, device):
    """Same architecture, framework initialisation (no pre-training, no fine-tuning), fixed seed."""
    from src.addendum.attribution import RANDOM_INIT_SEED

    torch.manual_seed(RANDOM_INIT_SEED)
    return build({"model": model_name, "views": "global", "num_classes": 2}, device).to(device).eval()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=("val", "test"))
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--selection", default=None)
    ap.add_argument("--log-root", default=None)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--datasets", nargs="*", default=["chaksu"])
    ap.add_argument("--models", nargs="*", default=["vmamba_t", *BASELINES])
    ap.add_argument("--methods", nargs="*", default=None, help="default: all (src/addendum/attribution.METHODS)")
    ap.add_argument("--randomization", action="store_true", help="also compute the random-init maps (A0 only)")
    ap.add_argument("--occl-patch", type=int, default=32)
    ap.add_argument("--occl-stride", type=int, default=16)
    ap.add_argument("--ig-steps", type=int, default=32)
    ap.add_argument("--del-steps", type=int, default=20)
    ap.add_argument("--random-orders", type=int, default=3)
    ap.add_argument("--amp", action="store_true", help="fp16 autocast for forward-only scoring on CUDA")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="first N images (smoke tests only)")
    a = ap.parse_args(argv)
    from src.addendum import attribution as A
    from src.data.datasets import DEFAULT_MANIFEST, read_manifest
    from src.data.paths import load_data_roots
    from src.predict import TestLockError, load_selection, log_test_access
    from run_xai import load_items

    methods = list(a.methods or A.METHODS)
    root = Path(a.runs_root)
    final = yaml.safe_load((REPO / "configs/final_model.yaml").read_text())
    a0_runs = [m["run_id"] for m in final["ensemble"]["members"]]
    seed1 = {b: next(r for r in yaml.safe_load((REPO / "configs/test_access/checkpoint2.yaml").read_text())["groups"][b]
                     if r.endswith("_s20261101")) for b in BASELINES}
    if a.split == "test":
        if not (a.final and a.selection and a.log_root):
            raise TestLockError("test attribution requires --final, --selection and --log-root")
        sel = load_selection(Path(a.selection))
        allowed = set(sel["runs"])
        wanted = set(a0_runs if "vmamba_t" in a.models else []) | {seed1[b] for b in a.models if b in seed1}
        if wanted - allowed:
            raise TestLockError(f"runs not in the frozen selection: {sorted(wanted - allowed)}")
        if set(methods) - set(sel.get("methods", [])) or set(a.datasets) - set(sel.get("datasets", [])):
            raise TestLockError("methods/datasets not in the frozen selection")
        log_test_access(Path(a.log_root), Path(a.selection), sel["purpose"], sorted(wanted), action="addendum_attr",
                        methods=methods, datasets=a.datasets, shard=f"{a.shard}/{a.num_shards}")
    elif a.final or a.selection:
        raise TestLockError("--final/--selection are for the test split only")

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    cache = None
    if a.cache:
        from src.data.cache import CacheReader
        cache = CacheReader(a.cache, DEFAULT_MANIFEST)
    manifest, roots = read_manifest(), load_data_roots(a.profile)
    out = Path(a.out) / a.split
    out.mkdir(parents=True, exist_ok=True)
    for d in a.datasets:
        items = load_items(d, a.split, manifest, roots, cache)
        if a.split == "val":
            assert set(manifest.set_index("node_id").loc[[it["node_id"] for it in items], "split"]) == {"val"}
        items = items[a.shard::a.num_shards][: a.limit]
        for model_name in a.models:
            runs = a0_runs if model_name == "vmamba_t" else [seed1[model_name]]
            members = [load_run(root, r, device)[0] for r in runs]
            ens = A.Ensemble(members, device, a.amp)
            rnd = None
            if a.randomization and model_name == "vmamba_t":
                rm = random_model(model_name, device)
                rnd = (rm, A.Ensemble([rm], device, a.amp))
            mth = [m for m in methods if model_name == "vmamba_t" or m in ("gradcam_pre", "occlusion", "ig")]
            jl = out / f"{model_name}__{d}__s{a.shard}.jsonl"
            done = {}
            if jl.exists():
                for line in jl.read_text(encoding="utf-8").splitlines():
                    r = json.loads(line)
                    done.setdefault(r["node_id"], set()).add(r["method"])
            pooled_maps = {}
            t0 = time.time()
            for k, it in enumerate(items):
                if set(mth) <= done.get(it["node_id"], set()):
                    continue
                x = it["x"]
                fov = A.fov_mask(x)
                prob = float(ens.prob(x[None])[0])
                maps = {}
                if any(m in A.GRADCAM for m in mth):
                    per = [A.gradcam_maps(mem, model_name, x[None], device) for mem in members]
                    for m in A.GRADCAM:
                        if m in mth:
                            maps[m] = torch.stack([p_[m][0] for p_ in per]).mean(0).numpy()
                if "occlusion" in mth:
                    maps["occlusion"] = A.occlusion_map(ens, x, a.occl_patch, a.occl_stride).numpy()
                if "ig" in mth:
                    maps["ig"] = A.ig_map(ens, x, a.ig_steps).numpy()
                rmaps = {}
                if rnd is not None:
                    rg = A.gradcam_maps(rnd[0], model_name, x[None], device)
                    for m in A.GRADCAM:
                        if m in mth:
                            rmaps[m] = rg[m][0].numpy()
                    if "occlusion" in mth:
                        rmaps["occlusion"] = A.occlusion_map(rnd[1], x, a.occl_patch, a.occl_stride).numpy()
                    if "ig" in mth:
                        rmaps["ig"] = A.ig_map(rnd[1], x, a.ig_steps).numpy()
                h = stable_int(it["node_id"])
                rng = np.random.default_rng([SEED, h])
                n_px = x.shape[1] * x.shape[2]
                rand_aucs = A.perturbation_aucs(ens, x, [rng.permutation(n_px) for _ in range(a.random_orders)],
                                                a.del_steps)
                d_rand = float(np.mean([r["deletion"] for r in rand_aucs]))
                i_rand = float(np.mean([r["insertion"] for r in rand_aucs]))
                with open(jl, "a", encoding="utf-8") as f:
                    for mi, m in enumerate(mth):
                        if m in done.get(it["node_id"], set()):
                            continue
                        order = A.saliency_order(maps[m], np.random.default_rng([SEED, h, mi]))
                        au = A.perturbation_aucs(ens, x, [order], a.del_steps)[0]
                        row = {"model": model_name, "dataset": d, "split": a.split, "node_id": it["node_id"],
                               "label": it["label"], "prob": prob, "method": m,
                               "deletion_auc": au["deletion"], "deletion_random": d_rand,
                               "deletion_delta": au["deletion"] - d_rand, "insertion_auc": au["insertion"],
                               "insertion_random": i_rand, "insertion_delta": au["insertion"] - i_rand,
                               "fov_fraction": float(fov.mean()), "map_zero_fov": bool(not (maps[m] * fov).sum() > 0),
                               "rho_random": A.spearman(A.pooled(maps[m]), A.pooled(rmaps[m])) if m in rmaps else None}
                        for reg, mask in it["masks"].items():
                            for key, v in A.region_metrics_fov(maps[m], mask, fov).items():
                                row[f"{reg}_{key}"] = v
                        f.write(json.dumps(row) + "\n")
                        pooled_maps.setdefault(m, {})[it["node_id"]] = A.pooled(maps[m], 48).astype(np.float16)
                print(f"{time.strftime('%H:%M:%S')} {model_name} {d} {a.split} {k + 1}/{len(items)} "
                      f"({time.time() - t0:.0f}s)", flush=True)
            if pooled_maps:
                npz = out / f"maps_{model_name}__{d}__s{a.shard}.npz"
                old = dict(np.load(npz, allow_pickle=False)) if npz.exists() else {}
                for m, dct in pooled_maps.items():
                    for nid, arr in dct.items():
                        old[f"{m}|{nid}"] = arr
                np.savez_compressed(npz, **old)
            del members, ens, rnd
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
