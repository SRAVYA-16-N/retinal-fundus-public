"""Config-driven, seeded, resumable training (train/val only; test access lives in src/predict.py).

    python -m src.train --config configs/models/resnet50.yaml --seed 20261101 --dataset chaksu \
        --gpu 0 --out runs [--lr 3e-4] [--cache <dir>] [--crop-cache <dir>] [--profile kaggle]

Decisions implemented (and recorded in each run's config):
- Data: the frozen manifest; train = eligible `split == "train"` rows of `--dataset`, val = eligible
  `split == "val"`. The test split is never loaded here.
- Loss: class-weighted cross-entropy. Weights from the *training* labels: w_c = N / (2 N_c).
  A loss value is the weighted mean sum(w_i l_i) / sum(w_i) over the samples it covers.
- Gradient accumulation: the micro-batches of one update group are loaded first; each micro-batch
  contributes sum(w_i l_i) / (group weight sum), so every update - including a shorter final group -
  uses exactly the weighted-mean gradient of its samples.
- Optimiser: AdamW (betas 0.9/0.999); weight decay on parameters with ndim > 1 only.
  Schedule per real optimiser update: linear warm-up for `warmup_epochs` epochs of updates, then
  cosine decay to 0 at the planned last update. Gradient-norm clipping `grad_clip` (after unscale).
- AMP: fp16 autocast + GradScaler on CUDA. A step is "skipped" when the scale decreases in
  `scaler.update()` (inf/NaN gradients); skipped steps do not advance the schedule or the update
  count and are recorded. More than `max_consecutive_skips` consecutive skips, or a non-finite loss
  (computed in fp32), aborts the run.
- Early stopping on validation loss (weighted CE with the training weights): stop after `patience`
  epochs without improvement > `min_delta`. Best checkpoint by validation ROC AUC (strictly higher;
  ties keep the earlier epoch). These are different decisions: when to stop vs. which weights to keep.
- Checkpoints: `last.pt` (full state, atomic write) after every epoch; `best.pt` (weights + epoch +
  validation metrics) when AUC improves. On completion the best weights produce `preds_val.parquet`
  and `COMPLETE.json` (artifact hashes); `last.pt` is then pruned unless `--keep-last`.
- Resume: a run directory with `last.pt` and no `COMPLETE.json` resumes automatically. The resolved
  config and data fingerprints must be identical, otherwise the run refuses. Restored: model,
  optimiser, scheduler, scaler, epoch, update count, early-stopping and best state, RNG states.
  Resume is at epoch granularity (an interrupted epoch restarts); with the per-(seed, epoch, index)
  data streams this is exact apart from GPU kernel nondeterminism (cuDNN / custom CUDA kernels).
- A different config under an existing run id is refused (no overwriting another experiment).
- Local/dual-view runs record the crop cache they use (rule, r, localizer checkpoint, centres and array
  hashes) in the data fingerprint, so resuming with a different crop cache is refused and the test-time
  crop cache can be checked against the training one. Crop-domain datasets record `image_itself`.
- Failures write `FAILED_<timestamp>.json` (traceback) and keep `last.pt` for inspection/resume.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from src.data.datasets import DEFAULT_MANIFEST, FundusDataset, read_manifest
from src.data.loader import make_loader, to_device
from src.data.paths import REPO_ROOT, load_data_roots
from src.metrics import roc_auc

FROZEN_MANIFEST_SHA256_LF = "c33e85b650581002ab98ee6572625030f031712faaf45a52511aee66ba40433d"
DEFAULTS = {
    "experiment": "baseline", "views": "global", "fusion": None, "pretrained": True,
    "lr": 3e-4, "weight_decay": 0.05, "epochs": 30, "warmup_epochs": 2, "batch_size": 16, "accum_steps": 2,
    "patience": 7, "min_delta": 0.0, "grad_clip": 1.0, "amp": True, "num_workers": 4,
    "max_consecutive_skips": 25, "eval_batch_size": 32,
}
PROTOCOL_KEYS = ("experiment", "model", "views", "fusion", "pretrained", "dataset", "seed", "lr", "weight_decay",
                 "epochs", "warmup_epochs", "batch_size", "accum_steps", "patience", "min_delta", "grad_clip", "amp",
                 "max_steps", "max_consecutive_skips", "crop_rule")


class ResumeMismatch(RuntimeError):
    pass


# ---------------------------------------------------------------- provenance helpers

def sha256_lf(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def code_fingerprint() -> dict:
    files = sorted(p for p in (REPO_ROOT / "src").rglob("*.py") if "__pycache__" not in p.parts)
    tree = {str(p.relative_to(REPO_ROOT)).replace("\\", "/"): sha256_lf(p) for p in files}
    commit = os.environ.get("PROJECT_COMMIT", "")
    if not commit:
        try:
            commit = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True,
                                    text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            commit = "unknown"
    return {"commit": commit, "src_tree_sha256": canonical_sha(tree)}


CROP_FINGERPRINT_KEYS = ("oracle", "rule", "r", "crop_diameters", "localizer_sha256", "centres_sha256", "n",
                         "local_sha256", "crop_info_sha256", "code_sha256_lf")


def crop_fingerprint(crop_cache) -> dict:
    """Provenance of the local-view source for a local/dual-view run."""
    if crop_cache is None:
        return {"source": "image_itself"}
    return {"source": "crop_cache", **{k: crop_cache.meta.get(k) for k in CROP_FINGERPRINT_KEYS}}


def data_fingerprint(manifest_path: Path, require_frozen: bool = True) -> dict:
    fp = {"manifest_sha256_lf": sha256_lf(manifest_path),
          "split_report_sha256_lf": sha256_lf(manifest_path.parent / "split_report.json"),
          "protocol_sha256_lf": sha256_lf(REPO_ROOT / "configs" / "protocol.yaml")}
    if require_frozen and fp["manifest_sha256_lf"] != FROZEN_MANIFEST_SHA256_LF:
        raise RuntimeError(f"manifest is not the frozen Checkpoint 1 manifest ({fp['manifest_sha256_lf']})")
    return fp


def environment() -> dict:
    env = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
           "platform": platform.platform(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(torch.cuda.current_device())
    try:
        import timm
        env["timm"] = timm.__version__
    except ImportError:
        pass
    return env


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    with open(tmp, "rb+") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ---------------------------------------------------------------- config

def load_config(path: Path | None, overrides: dict) -> dict:
    cfg = dict(DEFAULTS)
    if path is not None:
        cfg.update(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    for key in ("model", "dataset", "seed"):
        if cfg.get(key) is None:
            raise ValueError(f"config needs {key!r}")
    if cfg["views"] not in ("global", "local", "dual"):
        raise ValueError("views must be global, local or dual")
    if cfg["views"] == "dual" and cfg.get("fusion") not in ("concat", "gate"):
        raise ValueError("dual-view models need fusion: concat or gate")
    if cfg.get("lr") is None:
        raise ValueError("lr is not set in the config; pass --lr (LR grid) or record the chosen rate")
    cfg["lr"] = float(cfg["lr"])
    return cfg


def run_id(cfg: dict) -> str:
    fusion = f"_{cfg['fusion']}" if cfg["views"] == "dual" else ""
    view = "" if cfg["views"] == "global" else f"_{cfg['views']}"
    steps = f"_steps{cfg['max_steps']}" if cfg.get("max_steps") else ""
    return f"{cfg['experiment']}_{cfg['model']}{view}{fusion}_{cfg['dataset']}_lr{cfg['lr']:g}_s{cfg['seed']}{steps}"


def protocol_view(cfg: dict) -> dict:
    """The fields that define the experiment (hashed; must match on resume)."""
    return {k: cfg.get(k) for k in PROTOCOL_KEYS}


# ---------------------------------------------------------------- model

def build_model(cfg: dict) -> torch.nn.Module:
    if cfg["views"] == "global":
        from src.models.backbones import build_backbone

        return build_backbone(cfg["model"], num_classes=2, pretrained=cfg["pretrained"])
    from src.models.dual_view import build_view_model

    return build_view_model(cfg["model"], views=cfg["views"], fusion=cfg.get("fusion"), pretrained=cfg["pretrained"])


def forward(model, batch, views: str) -> torch.Tensor:
    if views == "global":
        return model(batch["image"])
    if views == "local":
        return model(batch["local"])
    return model(batch["image"], batch["local"])


def param_groups(model, weight_decay: float):
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.ndim > 1 else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def lr_factor(update: int, warmup: int, total: int) -> float:
    if warmup > 0 and update < warmup:
        return (update + 1) / warmup
    if total <= warmup:
        return 1.0
    progress = min(1.0, (update - warmup) / (total - warmup))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------- data

def class_weights(train_labels: np.ndarray) -> torch.Tensor:
    n = len(train_labels)
    counts = np.bincount(train_labels, minlength=2)
    if (counts == 0).any():
        raise ValueError(f"training labels lack a class: {counts.tolist()}")
    return torch.tensor(n / (2 * counts), dtype=torch.float32)


def make_datasets(cfg: dict, manifest: pd.DataFrame, roots, cache, crop_cache):
    kw = dict(datasets=[cfg["dataset"]], roots=roots, cache=cache, load_masks=False)
    if cfg["views"] != "global":
        kw.update(local_view=True, local_cache=crop_cache)
    train = FundusDataset(manifest, split="train", train=True, seed=cfg["seed"], **kw)
    val = FundusDataset(manifest, split="val", **kw)
    return train, val


@torch.no_grad()
def predict(model, ds, cfg, device, batch_size: int, num_workers: int) -> pd.DataFrame:
    model.eval()
    rows = []
    for batch in make_loader(ds, batch_size=batch_size, shuffle=False, seed=cfg["seed"], num_workers=num_workers):
        b = to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=cfg["amp"] and device.type == "cuda"):
            logits = forward(model, b, cfg["views"]).float()
        probs = torch.softmax(logits, dim=1)[:, 1]
        for i in range(len(batch["node_id"])):
            rows.append({"node_id": batch["node_id"][i], "image_id": batch["image_id"][i],
                         "dataset": batch["dataset"][i], "split": batch["split"][i],
                         "label": int(batch["label"][i]), "logit_0": float(logits[i, 0]),
                         "logit_1": float(logits[i, 1]), "logit": float(logits[i, 1] - logits[i, 0]),
                         "prob": float(probs[i])})
    df = pd.DataFrame(rows)
    if len(df) != len(ds) or df.node_id.duplicated().any() or set(df.node_id) != set(ds.rows.node_id):
        raise RuntimeError("prediction rows do not match the selected dataset exactly")
    return df


@torch.no_grad()
def evaluate_val(model, ds, cfg, device, weights) -> dict:
    preds = predict(model, ds, cfg, device, cfg["eval_batch_size"], cfg["num_workers"])
    y = torch.tensor(preds.label.to_numpy())
    logits = torch.tensor(preds[["logit_0", "logit_1"]].to_numpy(), dtype=torch.float32)
    w = weights[y]
    loss = float((F.cross_entropy(logits, y, reduction="none") * w).sum() / w.sum())
    return {"val_loss": loss, "val_auc": roc_auc(preds.label.to_numpy(), preds.prob.to_numpy()), "preds": preds}


# ---------------------------------------------------------------- training

def rng_state() -> dict:
    s = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s: dict) -> None:
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def accumulate_group(model, group, weights, device, scaler, use_amp: bool, views: str) -> tuple[float, float]:
    """Backward over one update group; returns (sum of weighted losses, sum of weights).

    Each micro-batch contributes sum(w_i l_i) / W_group, so the accumulated gradient equals the
    gradient of the weighted-mean loss over all samples of the group, whatever its size.
    """
    gw = float(sum(weights[b["label"]].sum() for b in group))
    loss_sum = 0.0
    for b in group:
        bd = to_device(b, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = forward(model, bd, views)
        y = bd["label"]
        per = F.cross_entropy(logits.float(), y, reduction="none") * weights.to(device)[y]
        loss = per.sum() / gw
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        scaler.scale(loss).backward()
        loss_sum += float(per.detach().sum())
    return loss_sum, gw


def apply_update(model, optimizer, scaler, scheduler, state: dict, use_amp: bool, grad_clip: float,
                 max_consecutive_skips: int) -> bool:
    """Optimizer step with AMP skip accounting. Returns True if a real update happened.

    A skipped step (GradScaler found inf/NaN gradients and lowered its scale) does not advance the
    scheduler or the update count; too many consecutive skips abort.
    """
    if grad_clip:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scale_before = scaler.get_scale() if use_amp else None
    scaler.step(optimizer)
    scaler.update()
    if use_amp and scaler.get_scale() < scale_before:
        state["skipped"] += 1
        state["consecutive_skips"] = state.get("consecutive_skips", 0) + 1
        if state["consecutive_skips"] > max_consecutive_skips:
            raise FloatingPointError(f"{state['consecutive_skips']} consecutive AMP-skipped steps")
        return False
    scheduler.step()
    state["updates"] += 1
    state["consecutive_skips"] = 0
    return True


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False  # reproducible algorithm choice; kernels may still be nondeterministic


def train(cfg: dict, out_root: Path, device: torch.device, manifest_path: Path = DEFAULT_MANIFEST, roots=None,
          cache=None, crop_cache=None, keep_last: bool = False, require_frozen: bool = True) -> Path:
    rid = run_id(cfg)
    run_dir = out_root / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    fingerprints = {"data": data_fingerprint(manifest_path, require_frozen), "code": code_fingerprint()}
    if cfg["views"] != "global":
        fingerprints["data"]["crops"] = crop_fingerprint(crop_cache)
    proto = protocol_view(cfg)
    proto_sha = canonical_sha(proto)
    cfg_file = run_dir / "config.json"
    if cfg_file.exists():
        prev = json.loads(cfg_file.read_text(encoding="utf-8"))
        if prev["protocol_sha256"] != proto_sha:
            raise ResumeMismatch(f"{rid}: existing run has a different configuration; refusing to overwrite")
        if prev["fingerprints"]["data"] != fingerprints["data"]:
            raise ResumeMismatch(f"{rid}: data fingerprint changed since the run started")
    if (run_dir / "COMPLETE.json").exists():
        print(f"{rid}: already complete", flush=True)
        return run_dir
    atomic_write_text(cfg_file, json.dumps({"run_id": rid, "config": cfg, "protocol": proto,
                                            "protocol_sha256": proto_sha, "fingerprints": fingerprints,
                                            "environment": environment()}, indent=2, default=str) + "\n")
    try:
        _train_loop(cfg, run_dir, device, manifest_path, roots, cache, crop_cache, proto_sha, fingerprints, keep_last)
    except BaseException as e:  # includes KeyboardInterrupt/SystemExit: interruptions leave evidence too
        atomic_write_text(run_dir / f"FAILED_{time.strftime('%Y%m%dT%H%M%S')}.json", json.dumps({
            "run_id": rid, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "error": repr(e),
            "traceback": traceback.format_exc()}, indent=2) + "\n")
        raise
    return run_dir


def _train_loop(cfg, run_dir, device, manifest_path, roots, cache, crop_cache, proto_sha, fingerprints, keep_last):
    seed_everything(cfg["seed"])
    roots = roots or load_data_roots(None)
    manifest = read_manifest(manifest_path)
    train_ds, val_ds = make_datasets(cfg, manifest, roots, cache, crop_cache)
    weights = class_weights(train_ds.rows.label.astype(int).to_numpy())
    model = build_model(cfg).to(device)
    optimizer = torch.optim.AdamW(param_groups(model, cfg["weight_decay"]), lr=cfg["lr"], betas=(0.9, 0.999))
    n_batches = math.ceil(len(train_ds) / cfg["batch_size"])
    upe = math.ceil(n_batches / cfg["accum_steps"])
    total = cfg["epochs"] * upe
    warmup = cfg["warmup_epochs"] * upe
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda u: lr_factor(u, warmup, total))
    use_amp = bool(cfg["amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    state = {"epoch": -1, "updates": 0, "skipped": 0, "best_auc": -math.inf, "best_epoch": None,
             "best_val_loss": math.inf, "stale_epochs": 0}
    history: list[dict] = []
    last = run_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck["protocol_sha256"] != proto_sha or ck["fingerprints"]["data"] != fingerprints["data"]:
            raise ResumeMismatch("last.pt belongs to a different configuration or data; refusing to resume")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        state, history = ck["state"], ck["history"]
        set_rng_state(ck["rng"])
        print(f"resumed {run_dir.name} after epoch {state['epoch']} ({state['updates']} updates)", flush=True)
    stopped_early = False
    max_steps = cfg.get("max_steps")
    for epoch in range(state["epoch"] + 1, cfg["epochs"]):
        if state["stale_epochs"] >= cfg["patience"]:
            stopped_early = True
            break
        t0 = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        loader = make_loader(train_ds, batch_size=cfg["batch_size"], shuffle=True, seed=cfg["seed"], epoch=epoch,
                             num_workers=cfg["num_workers"], pin_memory=device.type == "cuda")
        it = iter(loader)
        loss_sum = w_sum = 0.0
        epoch_updates = epoch_skips = 0
        while True:
            group = []
            for _ in range(cfg["accum_steps"]):
                try:
                    group.append(next(it))
                except StopIteration:
                    break
            if not group:
                break
            optimizer.zero_grad(set_to_none=True)
            ls, ws = accumulate_group(model, group, weights, device, scaler, use_amp, cfg["views"])
            loss_sum, w_sum = loss_sum + ls, w_sum + ws
            if apply_update(model, optimizer, scaler, scheduler, state, use_amp, cfg["grad_clip"],
                            cfg["max_consecutive_skips"]):
                epoch_updates += 1
            else:
                epoch_skips += 1
            if max_steps and state["updates"] >= max_steps:
                break
        if epoch_updates == 0:
            raise FloatingPointError(f"epoch {epoch}: no optimiser update was applied")
        ev = evaluate_val(model, val_ds, cfg, device, weights)
        improved_auc = ev["val_auc"] > state["best_auc"]
        if improved_auc:
            state["best_auc"], state["best_epoch"] = ev["val_auc"], epoch
            atomic_save({"model": model.state_dict(), "epoch": epoch, "val_auc": ev["val_auc"],
                         "val_loss": ev["val_loss"], "protocol_sha256": proto_sha, "fingerprints": fingerprints,
                         "config": cfg}, run_dir / "best.pt")
        if ev["val_loss"] < state["best_val_loss"] - cfg["min_delta"]:
            state["best_val_loss"], state["stale_epochs"] = ev["val_loss"], 0
        else:
            state["stale_epochs"] += 1
        state["epoch"] = epoch
        row = {"epoch": epoch, "train_loss": loss_sum / max(w_sum, 1e-12), "val_loss": ev["val_loss"],
               "val_auc": ev["val_auc"], "lr": optimizer.param_groups[0]["lr"], "updates": state["updates"],
               "epoch_updates": epoch_updates, "epoch_skipped_steps": epoch_skips, "best_epoch": state["best_epoch"],
               "stale_epochs": state["stale_epochs"], "seconds": round(time.time() - t0, 2),
               "peak_mem_gib": round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 3) if device.type == "cuda" else None}
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False, lineterminator="\n")
        atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "state": state,
                     "history": history, "rng": rng_state(), "protocol_sha256": proto_sha,
                     "fingerprints": fingerprints, "config": cfg}, last)
        print(json.dumps(row), flush=True)
        if max_steps and state["updates"] >= max_steps:
            break
    _finish(cfg, run_dir, device, val_ds, weights, model, state, stopped_early, keep_last)


def _finish(cfg, run_dir, device, val_ds, weights, model, state, stopped_early, keep_last):
    best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best["model"])
    ev = evaluate_val(model, val_ds, cfg, device, weights)
    if not math.isclose(ev["val_auc"], best["val_auc"], abs_tol=1e-6):
        raise RuntimeError(f"best.pt reload gives val AUC {ev['val_auc']} != recorded {best['val_auc']}")
    preds = ev["preds"].assign(run_id=run_dir.name, model=cfg["model"], seed=cfg["seed"], checkpoint="best.pt",
                               checkpoint_epoch=best["epoch"])
    preds["checkpoint_sha256"] = sha256_file(run_dir / "best.pt")
    preds["config_sha256"] = best["protocol_sha256"]
    preds["manifest_sha256"] = best["fingerprints"]["data"]["manifest_sha256_lf"]
    preds.to_parquet(run_dir / "preds_val.parquet", index=False)
    if not keep_last and (run_dir / "last.pt").exists():
        (run_dir / "last.pt").unlink()
    # Only immutable run artifacts are fingerprinted; logs (train.log) and failure records keep changing.
    names = ["config.json", "history.csv", "best.pt", "preds_val.parquet"] + (["last.pt"] if keep_last else [])
    artifacts = {n: sha256_file(run_dir / n) for n in names}
    atomic_write_text(run_dir / "COMPLETE.json", json.dumps({
        "run_id": run_dir.name, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "best_epoch": best["epoch"],
        "best_val_auc": best["val_auc"], "epochs_run": state["epoch"] + 1, "updates": state["updates"],
        "skipped_steps": state["skipped"], "stopped_early": stopped_early, "artifacts_sha256": artifacts,
        "last_pt_pruned": not keep_last}, indent=2) + "\n")
    print(f"{run_dir.name}: complete; best epoch {best['epoch']} val AUC {best['val_auc']:.4f}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--dataset", default="chaksu")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="integration runs only (part of the run id)")
    ap.add_argument("--gpu", type=int, default=0, help="local CUDA index (after CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--out", default=str(REPO_ROOT / "runs"))
    ap.add_argument("--profile", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--crop-cache", default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--keep-last", action="store_true")
    ap.add_argument("--final", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.final:
        raise SystemExit("training never touches the test split; use `python -m src.predict --final`")
    cfg = load_config(Path(a.config), {"seed": a.seed, "dataset": a.dataset, "lr": a.lr, "epochs": a.epochs,
                                       "max_steps": a.max_steps, "num_workers": a.num_workers})
    device = torch.device(f"cuda:{a.gpu}") if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    cache = crop_cache = None
    if a.cache:
        from src.data.cache import CacheReader
        cache = CacheReader(a.cache, DEFAULT_MANIFEST)
    if a.crop_cache:
        from src.data.crops import CropCacheReader
        crop_cache = CropCacheReader(a.crop_cache)
    train(cfg, Path(a.out), device, roots=load_data_roots(a.profile), cache=cache, crop_cache=crop_cache,
          keep_last=a.keep_last)
    return 0


if __name__ == "__main__":
    sys.exit(main())
