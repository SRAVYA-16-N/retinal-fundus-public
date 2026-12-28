"""Optic-disc centre localizer: ResNet-18 heatmap regression at 512 x 512.

    python -m src.models.od_localizer train --cache512 <dir> --out runs/od_localizer --seed 20261101 [--gpu 0]
    python -m src.models.od_localizer predict --cache512 <dir> --run runs/od_localizer --split train val
    python -m src.models.od_localizer predict ... --split test --final --selection <frozen yaml> --runs-root <runs>

Geometry and conventions:
- Input: the deterministic FOV stage at 512 (`transforms.resize_stage(size=512)`, cached with
  `python -m src.data.cache build --size 512 --datasets chaksu`): FOV-masked, cropped to the field,
  padded to a square, resized to 512. Coordinates are pixel centres in this 512 frame; native
  coordinates come from the recorded `Geometry` (`to_original`).
- Target: a Gaussian heatmap on a 128 x 128 grid (stride 4), sigma = 3 grid pixels, centred on the
  centroid of the Chaksu majority optic-disc mask (resized to 512 with nearest neighbour). Loss: mean
  squared error between the predicted and target heatmaps.
- Centre: argmax of the predicted heatmap, refined to sub-cell precision by a separable parabola fit on
  the log-heatmap at the argmax and its 4-neighbours (exact for a Gaussian peak; skipped at the border
  or for non-positive values), then x 4 + 1.5 (grid cell centre -> 512 pixel centre).
- Confidence: the heatmap peak value. Peak < LOW_CONFIDENCE (0.1) is flagged `low_confidence`; the
  centre is still used (no silent fallback) and the count is reported.
- Training data: eligible Chaksu `split == "train"` rows only (they all have majority masks).
  Augmentation: horizontal flip and rotation +-15 deg (applied to image and mask; the target is
  recomputed from the transformed mask), brightness/contrast/saturation +-0.1. Selection: the epoch
  with the lowest mean normalised centre error on Chaksu validation (distance / equivalent disc
  diameter, both in the 512 frame). Test images are never used for fitting or selection; test
  hit-rates are computed only through `--final` (logged in runs/final_log.txt).
- Hit: the predicted centre lies inside the ground-truth disc mask (512 frame).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

LOC_SIZE = 512
GRID = 128
STRIDE = LOC_SIZE // GRID
SIGMA = 3.0
LOW_CONFIDENCE = 0.1


class ODLocalizer(nn.Module):
    """ResNet-18 encoder (stride 32: 512 -> 16) + three x2 upsampling stages (16 -> 128) -> 128 x 128 heatmap."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        import timm

        self.encoder = timm.create_model("resnet18.a1_in1k", pretrained=pretrained, features_only=True,
                                         out_indices=(4,))
        ch = self.encoder.feature_info.channels()[-1]
        layers = []
        for i, out in enumerate((256, 128, 64)):
            layers += [nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                       nn.Conv2d(ch if i == 0 else layers[-3].out_channels, out, 3, padding=1, bias=False),
                       nn.BatchNorm2d(out), nn.ReLU(inplace=True)]
        self.decoder = nn.Sequential(*layers)
        self.head = nn.Conv2d(64, 1, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.encoder(x)[-1]
        h = self.head(self.decoder(f))
        if h.shape[-2:] != (x.shape[-2] // STRIDE, x.shape[-1] // STRIDE):
            raise RuntimeError(f"heatmap {tuple(h.shape)} does not match stride {STRIDE}")
        return h[:, 0]


# ---------------------------------------------------------------- targets and decoding

def mask_centroid(mask: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        raise ValueError("empty disc mask")
    return float(xs.mean()), float(ys.mean())


def equivalent_diameter(mask: np.ndarray) -> float:
    return 2.0 * math.sqrt(float((mask > 0).sum()) / math.pi)


def gaussian_target(cx: float, cy: float, grid: int = GRID, sigma: float = SIGMA) -> np.ndarray:
    """Heatmap with peak 1 at the (cx, cy) position given in 512-frame pixel coordinates."""
    gx, gy = (cx - (STRIDE - 1) / 2) / STRIDE, (cy - (STRIDE - 1) / 2) / STRIDE
    ys, xs = np.mgrid[:grid, :grid].astype(np.float32)
    return np.exp(-((xs - gx) ** 2 + (ys - gy) ** 2) / (2 * sigma ** 2)).astype(np.float32)


def _subpixel(lm: float, l0: float, lp: float) -> float:
    """Vertex offset of the parabola through log-values at -1, 0, +1 (exact for a Gaussian peak)."""
    den = lm - 2 * l0 + lp
    return 0.0 if den >= 0 else float(np.clip(0.5 * (lm - lp) / den, -0.5, 0.5))


def decode(heatmap: np.ndarray) -> dict:
    """Centre (512 frame), peak confidence and low-confidence flag from one (GRID, GRID) heatmap."""
    h = np.asarray(heatmap, dtype=np.float64)
    iy, ix = np.unravel_index(int(np.argmax(h)), h.shape)
    gx, gy = float(ix), float(iy)
    if 0 < ix < h.shape[1] - 1 and 0 < iy < h.shape[0] - 1 and h[iy, ix] > 0:
        nb = h[iy - 1:iy + 2, ix - 1:ix + 2]
        if (nb > 1e-6).all():
            lg = np.log(nb)
            gx += _subpixel(lg[1, 0], lg[1, 1], lg[1, 2])
            gy += _subpixel(lg[0, 1], lg[1, 1], lg[2, 1])
    peak = float(h[iy, ix])
    return {"x": gx * STRIDE + (STRIDE - 1) / 2, "y": gy * STRIDE + (STRIDE - 1) / 2, "peak": peak,
            "low_confidence": peak < LOW_CONFIDENCE}


# ---------------------------------------------------------------- data

class LocalizerData(torch.utils.data.Dataset):
    def __init__(self, cache512, node_ids: list[str], train: bool, seed: int):
        self.cache, self.ids, self.train, self.seed, self.epoch = cache512, list(node_ids), train, seed, 0
        missing = [n for n in self.ids if not cache512.present[cache512.row_of[n], 0]]
        if missing:
            raise ValueError(f"{len(missing)} localizer rows lack an OD mask, e.g. {missing[:3]}")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        from src.data.transforms import AugmentParams, augment, normalise

        img, masks, geom = self.cache.get(self.ids[i])
        od = masks["od"]
        if self.train:
            rng = np.random.default_rng([self.seed, self.epoch, i])
            p = AugmentParams(flip=bool(rng.random() < 0.5), angle=float(rng.uniform(-15, 15)),
                              crop_box=(0, 0, LOC_SIZE, LOC_SIZE), brightness=float(rng.uniform(0.9, 1.1)),
                              contrast=float(rng.uniform(0.9, 1.1)), saturation=float(rng.uniform(0.9, 1.1)))
            img, m = augment(img, {"od": od}, p)
            od = m["od"]
        cx, cy = mask_centroid(od)
        return {"image": torch.from_numpy(normalise(img)), "target": torch.from_numpy(gaussian_target(cx, cy)),
                "centre": torch.tensor([cx, cy], dtype=torch.float32), "diameter": equivalent_diameter(od),
                "mask": torch.from_numpy((od > 0).astype(np.uint8)), "node_id": self.ids[i]}


def _rows(manifest: pd.DataFrame, split: str, dataset: str = "chaksu") -> list[str]:
    r = manifest[(manifest.dataset == dataset) & (manifest.binary_eligible == "true") & (manifest.split == split)]
    return sorted(r.node_id)


@torch.no_grad()
def evaluate(model, data: LocalizerData, device, batch_size: int = 16) -> pd.DataFrame:
    model.eval()
    rows = []
    loader = torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=False, num_workers=0)
    for b in loader:
        heat = model(b["image"].to(device)).float().cpu().numpy()
        for i in range(len(b["node_id"])):
            d = decode(heat[i])
            cx, cy = b["centre"][i].tolist()
            mask = b["mask"][i].numpy()
            xi, yi = int(round(d["x"])), int(round(d["y"]))
            hit = 0 <= xi < LOC_SIZE and 0 <= yi < LOC_SIZE and bool(mask[yi, xi])
            dist = math.hypot(d["x"] - cx, d["y"] - cy)
            rows.append({"node_id": b["node_id"][i], "x512": d["x"], "y512": d["y"], "peak": d["peak"],
                         "low_confidence": d["low_confidence"], "gt_x512": cx, "gt_y512": cy,
                         "gt_diameter512": float(b["diameter"][i]), "distance512": dist,
                         "normalised_error": dist / float(b["diameter"][i]), "hit": hit})
    return pd.DataFrame(rows)


def train_localizer(cache512, manifest: pd.DataFrame, out: Path, seed: int, device, epochs: int = 40,
                    lr: float = 1e-3, batch_size: int = 16, pretrained: bool = True, num_workers: int = 2) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    if (out / "COMPLETE.json").exists():
        return json.loads((out / "COMPLETE.json").read_text())
    torch.manual_seed(seed)
    train = LocalizerData(cache512, _rows(manifest, "train"), train=True, seed=seed)
    val = LocalizerData(cache512, _rows(manifest, "val"), train=False, seed=seed)
    model = ODLocalizer(pretrained=pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * math.ceil(len(train) / batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, history = math.inf, []
    for epoch in range(epochs):
        t0 = time.time()
        train.epoch = epoch
        model.train()
        g = torch.Generator()
        g.manual_seed(seed * 1_000_003 + epoch)
        loader = torch.utils.data.DataLoader(train, batch_size=batch_size, shuffle=True, generator=g,
                                             num_workers=num_workers)
        total = 0.0
        for b in loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                pred = model(b["image"].to(device))
            loss = F.mse_loss(pred.float(), b["target"].to(device))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += float(loss) * len(b["node_id"])
        ev = evaluate(model, val, device)
        row = {"epoch": epoch, "train_mse": total / len(train), "val_mean_normalised_error": ev.normalised_error.mean(),
               "val_hit_rate": ev.hit.mean(), "val_low_confidence": int(ev.low_confidence.sum()),
               "seconds": round(time.time() - t0, 1)}
        history.append(row)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False, lineterminator="\n")
        print(json.dumps(row), flush=True)
        if row["val_mean_normalised_error"] < best:
            best = row["val_mean_normalised_error"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": row, "seed": seed}, out / "best.pt")
            ev.to_csv(out / "val_predictions.csv", index=False, lineterminator="\n")
    import hashlib

    done = {"best_epoch": int(min(history, key=lambda r: r["val_mean_normalised_error"])["epoch"]),
            "best_val": min(history, key=lambda r: r["val_mean_normalised_error"]),
            "best_pt_sha256": hashlib.sha256((out / "best.pt").read_bytes()).hexdigest(),
            "selection_rule": "lowest mean normalised centre error on Chaksu validation",
            "train_rows": len(train), "val_rows": len(val), "epochs": epochs, "lr": lr, "seed": seed}
    (out / "COMPLETE.json").write_text(json.dumps(done, indent=2) + "\n")
    return done


def load_localizer(run: Path, device) -> ODLocalizer:
    ck = torch.load(Path(run) / "best.pt", map_location="cpu", weights_only=False)
    m = ODLocalizer(pretrained=False)
    m.load_state_dict(ck["model"], strict=True)
    return m.to(device).eval()


@torch.no_grad()
def predict_centres(model, cache512, node_ids: list[str], device, batch_size: int = 16) -> pd.DataFrame:
    """Label- and mask-free centre predictions (native coordinates via the recorded geometry)."""
    from src.data.transforms import Geometry, normalise

    rows = []
    for s in range(0, len(node_ids), batch_size):
        ids = node_ids[s:s + batch_size]
        items = [cache512.get(n) for n in ids]
        x = torch.stack([torch.from_numpy(normalise(img)) for img, _, _ in items]).to(device)
        heat = model(x).float().cpu().numpy()
        for i, n in enumerate(ids):
            d = decode(heat[i])
            g = Geometry(**items[i][2])
            nx, ny = g.to_original(d["x"], d["y"])
            rows.append({"node_id": n, "x512": d["x"], "y512": d["y"], "x_native": nx, "y_native": ny,
                         "fov_side_native": g.side, "peak": d["peak"], "low_confidence": d["low_confidence"]})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    from src.data.cache import CacheReader
    from src.data.datasets import DEFAULT_MANIFEST, read_manifest

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--cache512", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--seed", type=int, default=20261101)
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--gpu", type=int, default=0)
    p = sub.add_parser("predict")
    p.add_argument("--cache512", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--split", nargs="+", required=True, choices=("train", "val", "test"))
    p.add_argument("--final", action="store_true")
    p.add_argument("--selection", default=None)
    p.add_argument("--runs-root", default=None, help="directory holding final_log.txt (required for test)")
    p.add_argument("--pred-dir", default=None, help="where centres_/eval_ files go (default: --run)")
    p.add_argument("--dataset", default="chaksu", choices=("chaksu", "papila"),
                   help="papila: centres only (its per-expert masks are evaluated by scripts/papila_localizer_eval.py)")
    p.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "predict" and "test" in a.split:
        from src.predict import TestLockError, log_test_access

        if not a.final or not a.selection or not a.runs_root:
            raise TestLockError("localizer test predictions/hit rates require --final, a frozen --selection "
                                "and --runs-root (the shared final_log.txt)")
        log_test_access(Path(a.runs_root), Path(a.selection), "od localizer centres + hit rate", [Path(a.run).name],
                        **({"target_dataset": a.dataset} if a.dataset != "chaksu" else {}))
    device = torch.device(f"cuda:{a.gpu}") if torch.cuda.is_available() else torch.device("cpu")
    cache512 = CacheReader(a.cache512, DEFAULT_MANIFEST, size=LOC_SIZE)
    manifest = read_manifest()
    if a.cmd == "train":
        print(json.dumps(train_localizer(cache512, manifest, Path(a.out), a.seed, device, epochs=a.epochs), indent=1))
        return 0
    model = load_localizer(Path(a.run), device)
    pred_dir = Path(a.pred_dir or a.run)
    pred_dir.mkdir(parents=True, exist_ok=True)
    tag = "" if a.dataset == "chaksu" else f"{a.dataset}_"
    for split in a.split:
        ids = _rows(manifest, split, a.dataset)
        predict_centres(model, cache512, ids, device).to_csv(pred_dir / f"centres_{tag}{split}.csv", index=False,
                                                            lineterminator="\n")
        if a.dataset == "chaksu" and (split != "test" or a.final):
            ev = evaluate(model, LocalizerData(cache512, ids, train=False, seed=0), device)
            ev.to_csv(pred_dir / f"eval_{split}.csv", index=False, lineterminator="\n")
            print(split, {"n": len(ev), "hit_rate": ev.hit.mean(), "mean_norm_error": ev.normalised_error.mean(),
                          "low_confidence": int(ev.low_confidence.sum())}, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
