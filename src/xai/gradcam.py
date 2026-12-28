"""Grad-CAM for the single-view classifiers (post hoc saliency; not intrinsic explainability).

Settings pre-declared in reports/checkpoint3_execution_plan.md §6 (fixed before any Checkpoint 3 test outcome):
- class score = the glaucoma logit (index 1) of the 2-class head;
- target activation = the last spatial feature map before global pooling (`target_module`);
- channel weights = spatial mean of d(score)/d(activation); map = ReLU(sum_c w_c * A_c);
- the map is upsampled bilinearly (align_corners=False) to the model input (384 x 384). Metrics use this positive,
  unnormalised map; min-max normalisation is for display only.

Activation layouts are detected from the classifier feature width C: (N, C, H, W) channels-first, (N, H, W, C)
channels-last, or (N, T, C) tokens (ViT: the model's prefix tokens are dropped and the rest reshaped to a square grid).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

GLAUCOMA = 1


def feature_width(model: nn.Module) -> int:
    for attr in ("num_features", "head_hidden_size"):
        v = getattr(model, attr, None)
        if isinstance(v, int) and v > 0:
            return v
    lin = [m for m in model.modules() if isinstance(m, nn.Linear)]
    if not lin:
        raise ValueError("cannot infer the feature width (no Linear layer)")
    return lin[-1].in_features


def target_module(model: nn.Module, name: str) -> nn.Module:
    """The last spatial feature stage of each supported backbone."""
    if name == "resnet50":
        return model.layer4
    if name in ("convnext_t", "maxvit_t", "mambaout_t"):
        return model.stages[-1]
    if name == "vit_s16":
        # class-token pooling: the last block's output patch tokens never reach the head (zero gradient), so the
        # target is the input to the last block's attention, where patch tokens do influence the class token
        return model.blocks[-1].norm1
    if name == "vmamba_t":
        # pre-declared target (execution plan §6): the last stage. VMamba's classifier applies a per-position
        # LayerNorm2d (classifier.norm) before average pooling, so this is not literally the last map before pooling;
        # the conflict was found after the Session C results and is reported as a limitation, not changed post hoc.
        return model.layers[-1]
    raise ValueError(f"no Grad-CAM target defined for {name!r}")


def to_nchw(a: torch.Tensor, width: int, prefix_tokens: int = 0) -> torch.Tensor:
    if a.ndim == 4:
        if a.shape[1] == width:
            return a
        if a.shape[-1] == width:
            return a.permute(0, 3, 1, 2)
        raise ValueError(f"4-D activation {tuple(a.shape)} has no axis of width {width}")
    if a.ndim == 3:
        tokens = a[:, prefix_tokens:, :]
        side = int(math.isqrt(tokens.shape[1]))
        if side * side != tokens.shape[1] or tokens.shape[-1] != width:
            raise ValueError(f"token activation {tuple(a.shape)} is not a square grid of width {width}")
        return tokens.transpose(1, 2).reshape(a.shape[0], width, side, side)
    raise ValueError(f"unsupported activation rank {a.ndim}")


class GradCAM:
    """Grad-CAM on `module`; call with a normalised (N, 3, H, W) batch."""

    def __init__(self, model: nn.Module, module: nn.Module, width: int | None = None):
        self.model, self.width = model, width or feature_width(model)
        self.prefix = int(getattr(model, "num_prefix_tokens", 0) or 0)
        self._act = None
        self.calls = 0
        self._h = module.register_forward_hook(self._hook)

    def _hook(self, _m, _inp, out):
        out = out[0] if isinstance(out, (tuple, list)) else out
        if out.requires_grad:  # other forward passes (e.g. deletion/insertion scoring under no_grad) are ignored
            out.retain_grad()
        self._act = out
        self.calls += 1

    def close(self) -> None:
        self._h.remove()

    def __call__(self, x: torch.Tensor, class_idx: int = GLAUCOMA) -> dict:
        self.model.eval()
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            self.model.zero_grad(set_to_none=True)
            logits = self.model(x).float()
            if logits.ndim != 2 or logits.shape[1] <= class_idx:
                raise ValueError(f"unexpected logits shape {tuple(logits.shape)}")
            logits[:, class_idx].sum().backward()
            act, grad = self._act, self._act.grad
            if grad is None:
                raise RuntimeError("no gradient reached the target activation")
            a = to_nchw(act.detach().float(), self.width, self.prefix)
            g = to_nchw(grad.detach().float(), self.width, self.prefix)
        w = g.mean(dim=(2, 3), keepdim=True)
        cam_lo = F.relu((w * a).sum(dim=1))  # (N, h, w)
        cam = F.interpolate(cam_lo[:, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        return {"cam": cam, "cam_lowres": cam_lo, "logits": logits.detach(),
                "prob": torch.softmax(logits.detach(), dim=1)[:, class_idx],
                "grad_abs_mean": float(g.abs().mean()), "activation_shape": tuple(act.shape)}


def check_map(cam: torch.Tensor) -> dict:
    """Per-image sanity flags: finite and non-constant (a constant map carries no localisation)."""
    flat = cam.reshape(cam.shape[0], -1)
    return {"finite": torch.isfinite(flat).all(dim=1).tolist(),
            "nonconstant": (flat.max(dim=1).values - flat.min(dim=1).values > 0).tolist()}
