"""Attribution methods and metrics for the pre-registered addendum (post-hoc to the original protocol).

Score explained everywhere: the glaucoma log-odds. For the final model (A0) the score is the ENSEMBLE log-odds
s(x) = logit(mean_k softmax_k(x)[1]) over the five seeds; Grad-CAM, which is defined per network, is computed for
each seed's own glaucoma logit and the five maps are averaged. Baselines use their seed-1 network.

Methods (all maps are non-negative, in the 384 x 384 model-input frame):
- gradcam_pre     Grad-CAM at VMamba `layers[-1]` (before classifier.norm) = the original pre-declared target
- gradcam_stage3  Grad-CAM at VMamba `layers[-2].blocks` (384 channels, 24 x 24)
- gradcam_post    Grad-CAM at VMamba `classifier.norm` (after the per-position LayerNorm). For VMamba the logit is
                  sum_p W . N_p / HW + b, so this map is the exact positive per-position contribution
- occlusion       mean drop of s(x) when a 32 x 32 patch (stride 16) is set to the mean colour (0 after
                  normalisation), averaged over the patches covering each pixel; ReLU
- ig              Integrated Gradients of s(x), 32 midpoint steps, black baseline ((0 - mean) / std per channel),
                  summed over channels; ReLU
Baselines: gradcam_pre / gradcam_post / gradcam_stage3 all use the backbone's own pre-declared Grad-CAM target
(src/xai/gradcam.target_module), the closest analogue; occlusion and ig are identical.

Region metrics (inside the field of view, FOV): FOV = pixels whose maximum RGB value in the model input exceeds
10/255, holes filled. enrichment = (map mass in region / map mass in FOV) / (region area / FOV area); pointing hit
= the FOV maximum (first in row-major order) lies in the region; random pointing = region area / FOV area. A map that
is zero everywhere in the FOV counts as enrichment 0 and a pointing miss (conservative; the count is reported).
Randomisation check: Spearman correlation (24 x 24 average-pooled maps) between the trained-model map and the map of
one randomly initialised network of the same architecture (seed 20261024), same method and settings; undefined
(NaN) when either map is constant. Faithfulness: deletion / insertion of the glaucoma ENSEMBLE PROBABILITY (src/xai/
metrics.perturbation_curve: 20 steps, mean-colour baseline), saliency order vs 3 random orders shared by all methods
of the same image; delta = AUC(saliency) - mean AUC(random).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

METHODS = ("gradcam_pre", "gradcam_stage3", "gradcam_post", "occlusion", "ig")
GRADCAM = ("gradcam_pre", "gradcam_stage3", "gradcam_post")
FOV_THRESHOLD = 10 / 255
RANDOM_INIT_SEED = 20261024


# ----------------------------------------------------------------------------- frame and regions
def fov_mask(x: torch.Tensor) -> np.ndarray:
    from scipy.ndimage import binary_fill_holes

    from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD

    rgb = x.detach().cpu().numpy() * IMAGENET_STD[:, None, None] + IMAGENET_MEAN[:, None, None]
    return binary_fill_holes(rgb.max(0) > FOV_THRESHOLD)


def region_metrics_fov(cam: np.ndarray, region: np.ndarray, fov: np.ndarray) -> dict:
    cam = np.asarray(cam, np.float64) * fov
    reg = (np.asarray(region) > 0) & fov
    total, a_fov = cam.sum(), fov.sum()
    area = reg.sum() / a_fov if a_fov else float("nan")
    zero = not total > 0
    if zero:
        return {"enrichment": 0.0, "pointing_hit": False, "pointing_random": float(area), "map_zero": True,
                "mass_ratio": 0.0, "area_ratio": float(area)}
    mass = cam[reg].sum() / total
    first = int(np.argmax(cam.ravel()))
    return {"enrichment": float(mass / area) if area > 0 else float("nan"), "pointing_hit": bool(reg.ravel()[first]),
            "pointing_random": float(area), "map_zero": False, "mass_ratio": float(mass), "area_ratio": float(area)}


def pooled(cam: np.ndarray, size: int = 24) -> np.ndarray:
    return F.adaptive_avg_pool2d(torch.as_tensor(np.asarray(cam, np.float32))[None, None], (size, size))[0, 0].numpy()


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    a, b = np.ravel(a), np.ravel(b)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


# ----------------------------------------------------------------------------- scores
class Ensemble:
    """Glaucoma probability / log-odds of a list of 2-class networks (mean of softmax[1])."""

    def __init__(self, members, device, amp: bool):
        self.members, self.device, self.amp = members, device, amp and device.type == "cuda"

    def _autocast(self):
        return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.amp)

    @torch.no_grad()
    def prob(self, x: torch.Tensor, batch: int = 32) -> torch.Tensor:
        out = []
        for i in range(0, len(x), batch):
            xb = x[i:i + batch].to(self.device)
            with self._autocast():
                out.append(torch.stack([torch.softmax(m(xb).float(), 1)[:, 1] for m in self.members]).mean(0).cpu())
        return torch.cat(out)

    def logodds(self, x: torch.Tensor, batch: int = 32) -> torch.Tensor:
        p = self.prob(x, batch).double().clamp(1e-7, 1 - 1e-7)
        return torch.log(p / (1 - p)).float()

    def logodds_grad(self, x: torch.Tensor) -> torch.Tensor:
        """d s / d x for a batch (fp32, gradients through every member)."""
        x = x.to(self.device).detach().requires_grad_(True)
        with torch.enable_grad():
            p = torch.stack([torch.softmax(m(x).float(), 1)[:, 1] for m in self.members]).mean(0).clamp(1e-7, 1 - 1e-7)
            torch.log(p / (1 - p)).sum().backward()
        return x.grad.detach().cpu()


# ----------------------------------------------------------------------------- methods
def gradcam_maps(member, model_name: str, x: torch.Tensor, device) -> dict:
    """Grad-CAM of one network's glaucoma logit at the three targets from ONE forward/backward pass."""
    from src.xai.gradcam import feature_width, target_module, to_nchw

    if model_name == "vmamba_t":
        targets = {"gradcam_pre": (member.layers[-1], 768), "gradcam_stage3": (member.layers[-2].blocks, 384),
                   "gradcam_post": (member.classifier.norm, 768)}
    else:
        targets = {"gradcam_pre": (target_module(member, model_name), feature_width(member))}
    acts, hooks = {}, []
    for name, (mod, _w) in targets.items():
        def hook(_m, _i, out, name=name):
            out = out[0] if isinstance(out, (tuple, list)) else out
            out.retain_grad()
            acts[name] = out
        hooks.append(mod.register_forward_hook(hook))
    prefix = int(getattr(member, "num_prefix_tokens", 0) or 0)
    try:
        with torch.enable_grad():
            member.zero_grad(set_to_none=True)
            xx = x.to(device).detach().requires_grad_(True)
            member(xx).float()[:, 1].sum().backward()
    finally:
        for h in hooks:
            h.remove()
    out = {}
    for name, (_m, w) in targets.items():
        a = to_nchw(acts[name].detach().float(), w, prefix)
        g = to_nchw(acts[name].grad.detach().float(), w, prefix)
        lo = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(1))
        out[name] = F.interpolate(lo[:, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0].cpu()
    if model_name != "vmamba_t":
        out["gradcam_stage3"] = out["gradcam_post"] = out["gradcam_pre"]
    return out


def occlusion_map(ens: Ensemble, x: torch.Tensor, patch: int = 32, stride: int = 16, batch: int = 64) -> torch.Tensor:
    """x: (3, H, W). Mean drop of the ensemble log-odds per pixel over the covering patches; ReLU."""
    _, H, W = x.shape
    base = ens.logodds(x[None])[0]
    coords = [(i, j) for i in range(0, H - patch + 1, stride) for j in range(0, W - patch + 1, stride)]
    heat, cnt = torch.zeros(H, W), torch.zeros(H, W)
    for b in range(0, len(coords), batch):
        chunk = coords[b:b + batch]
        xb = x[None].repeat(len(chunk), 1, 1, 1)
        for k, (i, j) in enumerate(chunk):
            xb[k, :, i:i + patch, j:j + patch] = 0.0
        drop = base - ens.logodds(xb, batch)
        for (i, j), d in zip(chunk, drop):
            heat[i:i + patch, j:j + patch] += d
            cnt[i:i + patch, j:j + patch] += 1
    return F.relu(heat / cnt.clamp(min=1))


def ig_map(ens: Ensemble, x: torch.Tensor, steps: int = 32, batch: int = 8) -> torch.Tensor:
    from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD

    black = torch.as_tensor((0 - IMAGENET_MEAN) / IMAGENET_STD, dtype=x.dtype)[:, None, None].expand_as(x)
    alphas = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps
    total = torch.zeros_like(x)
    for b in range(0, steps, batch):
        a = alphas[b:b + batch][:, None, None, None]
        total += ens.logodds_grad(black[None] + a * (x - black)[None]).sum(0)
    return F.relu(((x - black) * total / steps).sum(0))


# ----------------------------------------------------------------------------- faithfulness
def perturbation_aucs(ens: Ensemble, x: torch.Tensor, orders: list[np.ndarray], steps: int) -> list[dict]:
    from src.xai.metrics import curve_auc, perturbation_curve

    score = lambda b: ens.prob(b)  # noqa: E731 - ensemble glaucoma probability
    return [{m: curve_auc(perturbation_curve(score, x, o, m, steps)) for m in ("deletion", "insertion")} for o in orders]


def saliency_order(cam: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    from src.xai.metrics import saliency_order as so

    return so(cam, rng)
