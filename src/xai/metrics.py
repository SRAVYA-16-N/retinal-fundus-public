"""Quantitative saliency metrics (plan Week 4; settings pre-declared in reports/checkpoint3_execution_plan.md §6).

All metrics use the positive, unnormalised Grad-CAM map in the 384 x 384 model-input frame and masks transformed with
the image's own recorded geometry (nearest neighbour).

- mass_ratio(region) = sum(map inside region) / sum(map); area_ratio(region) = region pixels / image pixels;
  enrichment = mass_ratio / area_ratio (1 = no preference for the region). Undefined (NaN) for an all-zero map or an
  empty region.
- pointing hit = the first maximum of the map in row-major order lies inside the region (a deterministic tie rule);
  the fraction of all maximal pixels inside the region is reported as well.
- deletion / insertion: pixels ordered by decreasing saliency, ties broken by a fixed random permutation; `steps`
  equal chunks. Deletion replaces the chunk (all channels) with the baseline value, insertion starts from the baseline
  image and restores it. Baseline = 0 in normalised space (the ImageNet mean colour). The score is the model's
  glaucoma probability; the curve has steps + 1 points at fractions 0, 1/steps, ..., 1 and its AUC is the trapezoid
  area. Random control: the same procedure with random pixel orders. Lower deletion AUC / higher insertion AUC than
  random indicates the ordering targets evidence the model uses; perturbed images are off the training distribution,
  so results depend on the baseline and on perturbation artefacts.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch


def region_metrics(cam: np.ndarray, region: np.ndarray) -> dict:
    cam = np.asarray(cam, dtype=np.float64)
    reg = np.asarray(region) > 0
    if cam.shape != reg.shape:
        raise ValueError(f"map {cam.shape} and region {reg.shape} differ")
    total, area = cam.sum(), reg.mean()
    mass = float(cam[reg].sum() / total) if total > 0 else float("nan")
    enrich = mass / area if area > 0 and not np.isnan(mass) else float("nan")
    flat = cam.ravel()
    first = int(np.argmax(flat))
    peaks = flat == flat.max()
    return {"mass_ratio": mass, "area_ratio": float(area), "enrichment": float(enrich),
            "pointing_hit": bool(reg.ravel()[first]) if total > 0 else False,
            "peak_fraction_inside": float(reg.ravel()[peaks].mean()) if total > 0 else float("nan"),
            "region_empty": bool(not reg.any()), "map_zero": bool(total <= 0)}


def saliency_order(cam: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    flat = np.asarray(cam, dtype=np.float64).ravel()
    tie = rng.permutation(flat.size)
    return np.lexsort((tie, -flat))  # primary: decreasing saliency; ties: fixed random order


def perturbation_curve(score_fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, order: np.ndarray,
                       mode: str, steps: int = 20, baseline: float = 0.0) -> np.ndarray:
    """Glaucoma probability after removing (deletion) or restoring (insertion) pixels in `order`."""
    if mode not in ("deletion", "insertion"):
        raise ValueError(mode)
    c, h, w = x.shape
    n = h * w
    bounds = np.linspace(0, n, steps + 1).round().astype(int)
    base = torch.full_like(x, baseline)
    frames = []
    for k in bounds:
        keep = torch.zeros(n, dtype=torch.bool, device=x.device)
        keep[torch.as_tensor(order[:k], device=x.device)] = True
        keep = keep.view(1, h, w)
        frames.append(torch.where(keep, base, x) if mode == "deletion" else torch.where(keep, x, base))
    with torch.no_grad():
        return score_fn(torch.stack(frames)).detach().float().cpu().numpy()


def curve_auc(curve: np.ndarray) -> float:
    xs = np.linspace(0.0, 1.0, len(curve))
    return float(np.trapezoid(curve, xs))


def deletion_insertion(score_fn, x: torch.Tensor, cam: np.ndarray, steps: int = 20, random_orders: int = 3,
                       seed: int = 20261018) -> dict:
    rng = np.random.default_rng(seed)
    order = saliency_order(cam, rng)
    out = {}
    for mode in ("deletion", "insertion"):
        cur = perturbation_curve(score_fn, x, order, mode, steps)
        rand = [curve_auc(perturbation_curve(score_fn, x, rng.permutation(order.size), mode, steps))
                for _ in range(random_orders)]
        out[mode] = {"auc": curve_auc(cur), "random_auc_mean": float(np.mean(rand)), "random_aucs": rand,
                     "curve": cur.tolist()}
    return out
