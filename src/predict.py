"""Predictions from saved best checkpoints; the ONLY code path that can touch a test split.

    python -m src.predict --final --selection configs/test_access/<name>.yaml --runs-root runs \
        [--cache <dir>] [--crop-cache <dir>] [--oracle-crops <dir>] [--profile kaggle]

Test lock:
- `--split test` (the default for --final) requires `--final` and a selection file with
  `status: frozen`, listing the exact `runs` (run ids) and the `purpose`. Selection files are
  written and committed before test access, after all validation-based choices are fixed.
- Every listed run must be complete; its best.pt SHA-256 must equal the hash recorded in its
  COMPLETE.json (no swapped checkpoints).
- Before any test image is read, one JSON line is appended to `<runs-root>/final_log.txt`
  (time, selection SHA-256, runs, purpose, commit, command, oracle flag). The log is append-only.
- Each run gets `preds_test.parquet` (or `preds_test_oracle.parquet`). An existing test prediction
  file made under a different selection is never overwritten.
- `--oracle-crops`: evaluation diagnostic only (ground-truth disc crops); requires a crop cache with
  `oracle: true`, never alters the deployed predictions, writes separate files.
- Local/dual-view runs: the test crop cache must come from the same rule, r, crop code and localizer
  checkpoint as the run's training crops (recorded in its config.json), checked before the log entry.
- Other commands that read test images (localizer test centres, test crop builds) log through
  `log_test_access` into the same `<runs-root>/final_log.txt`.
Validation predictions are produced by training itself (preds_val.parquet).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import yaml

from src.data.datasets import DEFAULT_MANIFEST, FundusDataset, read_manifest
from src.data.paths import REPO_ROOT, load_data_roots
from src.train import build_model, code_fingerprint, predict, sha256_file, sha256_lf


class TestLockError(PermissionError):
    pass


def load_selection(path: Path) -> dict:
    sel = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(sel, dict) or sel.get("status") != "frozen":
        raise TestLockError(f"{path}: selection must have status: frozen")
    if not sel.get("runs") or not sel.get("purpose"):
        raise TestLockError(f"{path}: selection needs non-empty `runs` and `purpose`")
    return sel


def verify_run(run_dir: Path) -> dict:
    done_path = run_dir / "COMPLETE.json"
    if not done_path.exists():
        raise TestLockError(f"{run_dir.name}: not complete")
    done = json.loads(done_path.read_text(encoding="utf-8"))
    if sha256_file(run_dir / "best.pt") != done["artifacts_sha256"]["best.pt"]:
        raise TestLockError(f"{run_dir.name}: best.pt differs from the checkpoint recorded at completion")
    return done


def append_access_log(runs_root: Path, entry: dict) -> None:
    runs_root.mkdir(parents=True, exist_ok=True)
    with open(runs_root / "final_log.txt", "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


CROP_MATCH_KEYS = ("rule", "r", "crop_diameters", "localizer_sha256", "code_sha256_lf")


def check_crop_provenance(run_name: str, train_crops: dict | None, crop_cache) -> None:
    """The deployed test crops must be made exactly like the run's training crops."""
    if not train_crops:
        raise TestLockError(f"{run_name}: config.json records no crop provenance")
    if train_crops.get("source") == "image_itself":
        return
    if crop_cache is None:
        raise TestLockError(f"{run_name}: trained with a crop cache; pass --crop-cache")
    if crop_cache.meta.get("oracle"):
        raise TestLockError(f"{run_name}: --crop-cache must be a predicted (non-oracle) crop cache")
    for k in CROP_MATCH_KEYS:
        if crop_cache.meta.get(k) != train_crops.get(k):
            raise TestLockError(f"{run_name}: test crop cache {k} differs from the training crops")


def log_test_access(runs_root: Path, selection_path: Path, purpose: str, runs: list[str], **extra) -> dict:
    """Validate a frozen selection and append one access entry before any test image is read."""
    sel = load_selection(selection_path)
    append_access_log(runs_root, {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "split": "test", "selection": str(selection_path),
        "selection_sha256": sha256_lf(selection_path), "purpose": purpose, "runs": runs,
        "commit": code_fingerprint()["commit"], "command": " ".join(sys.argv), **extra})
    return sel


ELIGIBLE_TARGETS = ("chaksu", "papila", "acrima", "rimone_dl")  # partitioned, label-verified (protocol scope)


def final_predictions(selection_path: Path, runs_root: Path, device: torch.device, roots, cache=None,
                      crop_cache=None, oracle_crops=None, manifest_path: Path = DEFAULT_MANIFEST,
                      split: str = "test", target_dataset: str | None = None, pred_root: Path | None = None) -> list[Path]:
    """Test predictions of every selected run. Default: each run's own dataset, written into the run directory
    (Checkpoint 2 behaviour). With `target_dataset` (Checkpoint 3 transfer): predictions on that dataset's test
    partition, allowed only for single-view runs and only if the frozen selection lists the target in `targets`;
    written to `<pred_root or run dir>/<run>/preds_<split>_<target>.parquet`."""
    sel = load_selection(selection_path)
    sel_sha = sha256_lf(selection_path)
    run_dirs = [runs_root / r for r in sel["runs"]]
    dones = {d.name: verify_run(d) for d in run_dirs}
    oracle = oracle_crops is not None
    if oracle and not oracle_crops.meta.get("oracle"):
        raise TestLockError("--oracle-crops must point to an oracle crop cache")
    if target_dataset is not None:
        if target_dataset not in ELIGIBLE_TARGETS:
            raise TestLockError(f"target {target_dataset!r} is not an eligible, partitioned dataset")
        if target_dataset not in (sel.get("targets") or []):
            raise TestLockError(f"target {target_dataset!r} is not listed in the frozen selection's `targets`")
        if oracle:
            raise TestLockError("oracle crops are not defined for cross-dataset prediction")
    out_name = (f"preds_{split}{'_oracle' if oracle else ''}.parquet" if target_dataset is None
                else f"preds_{split}_{target_dataset}.parquet")

    def out_dir(d: Path) -> Path:
        return (Path(pred_root) / d.name) if pred_root is not None else d

    for d in run_dirs:
        rec = json.loads((d / "config.json").read_text(encoding="utf-8"))
        if target_dataset is not None and rec["config"]["views"] != "global":
            raise TestLockError(f"{d.name}: cross-dataset prediction is defined for single-view runs only")
        if rec["config"]["views"] != "global" and not oracle:
            check_crop_provenance(d.name, rec["fingerprints"]["data"].get("crops"), crop_cache)
    for d in run_dirs:
        existing = out_dir(d) / out_name
        if existing.exists():
            prev = pd.read_parquet(existing, columns=["selection_sha256"]).selection_sha256.iloc[0]
            if prev != sel_sha:
                raise TestLockError(f"{d.name}: {out_name} exists from another selection; refusing to overwrite")
    append_access_log(runs_root, {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "split": split, "selection": str(selection_path),
        "selection_sha256": sel_sha, "purpose": sel["purpose"], "runs": sel["runs"], "oracle": oracle,
        **({"target_dataset": target_dataset} if target_dataset is not None else {}),
        "commit": code_fingerprint()["commit"], "command": " ".join(sys.argv)})
    manifest = read_manifest(manifest_path)
    written = []
    for d in run_dirs:
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))["config"]
        model = build_model({**cfg, "pretrained": False}).to(device)
        best = torch.load(d / "best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(best["model"], strict=True)
        kw = dict(datasets=[target_dataset or cfg["dataset"]], roots=roots, cache=cache, load_masks=False)
        if cfg["views"] != "global":
            kw.update(local_view=True, local_cache=oracle_crops if oracle else crop_cache, allow_oracle=oracle)
        ds = FundusDataset(manifest, split=split, **kw)
        preds = predict(model, ds, cfg, device, cfg.get("eval_batch_size", 32), cfg.get("num_workers", 0))
        preds = preds.assign(run_id=d.name, model=cfg["model"], seed=cfg["seed"], checkpoint="best.pt",
                             checkpoint_epoch=best["epoch"], checkpoint_sha256=dones[d.name]["artifacts_sha256"]["best.pt"],
                             config_sha256=best["protocol_sha256"],
                             manifest_sha256=best["fingerprints"]["data"]["manifest_sha256_lf"],
                             selection_sha256=sel_sha, oracle_crops=oracle)
        if target_dataset is not None:
            preds = preds.assign(train_dataset=cfg["dataset"], target_dataset=target_dataset,
                                 source_commit=code_fingerprint()["commit"])
        od = out_dir(d)
        od.mkdir(parents=True, exist_ok=True)
        preds.to_parquet(od / out_name, index=False)
        written.append(od / out_name)
        print(f"{d.name}: {len(preds)} {split} predictions", flush=True)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--selection", required=True)
    ap.add_argument("--split", default="test", choices=("test",))
    ap.add_argument("--runs-root", default=str(REPO_ROOT / "runs"))
    ap.add_argument("--profile", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--crop-cache", default=None)
    ap.add_argument("--oracle-crops", default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--target-dataset", default=None, choices=ELIGIBLE_TARGETS)
    ap.add_argument("--pred-root", default=None, help="write predictions here instead of into the run directories")
    a = ap.parse_args(argv)
    if not a.final:
        raise TestLockError("test predictions require --final (see module docstring)")
    device = torch.device(f"cuda:{a.gpu}") if torch.cuda.is_available() else torch.device("cpu")
    cache = crop_cache = oracle = None
    if a.cache:
        from src.data.cache import CacheReader
        cache = CacheReader(a.cache, DEFAULT_MANIFEST)
    if a.crop_cache or a.oracle_crops:
        from src.data.crops import CropCacheReader
        crop_cache = CropCacheReader(a.crop_cache) if a.crop_cache else None
        oracle = CropCacheReader(a.oracle_crops) if a.oracle_crops else None
    final_predictions(Path(a.selection), Path(a.runs_root), device, load_data_roots(a.profile), cache, crop_cache,
                      oracle, target_dataset=a.target_dataset, pred_root=Path(a.pred_root) if a.pred_root else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
