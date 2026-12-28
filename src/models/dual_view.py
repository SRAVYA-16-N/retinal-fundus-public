"""Dual-view classifier: global fundus view + optic-disc (local) view through ONE shared backbone.

    model = build_view_model("vmamba_t", views="dual", fusion="gate")
    logits = model(global_x, local_x)        # (N, 2)

- Shared backbone: both views pass through the same weights (one batched forward of 2N images,
  then split), giving features f_g, f_l of dimension d.
- fusion="concat": logits = Linear(2d -> 2)([f_g ; f_l]).
- fusion="gate" (proposed): per-channel sigmoid gate g = sigmoid(W [f_g ; f_l] + b) in (0,1)^d,
  fused = g * f_g + (1 - g) * f_l, logits = Linear(d -> 2)(fused). g -> 1 favours the global view.
  The gate bias starts at 0 (g = 0.5: equal weighting).
- views="local": logits = Linear(d -> 2)(f_l) (A1). views="global" models are plain backbones
  (src.models.backbones.build_backbone), not built here.
- `last_gate` holds the most recent gate tensor (detached) so callers can summarise gate values
  (mean, per-sample mean, fraction > 0.5) without changing the forward signature.
Supported backbones for dual/local: vmamba_t, convnext_t, mambaout_t (plan C1/C2), plus any other
registry backbone for testing.
"""

from __future__ import annotations

import torch
from torch import nn

DUAL_BACKBONES = ("vmamba_t", "convnext_t", "mambaout_t")


class ViewModel(nn.Module):
    def __init__(self, backbone: nn.Module, dim: int, views: str, fusion: str | None):
        super().__init__()
        if views not in ("local", "dual"):
            raise ValueError("views must be 'local' or 'dual' (global models are plain backbones)")
        if views == "dual" and fusion not in ("concat", "gate"):
            raise ValueError("dual-view fusion must be 'concat' or 'gate'")
        self.backbone, self.dim, self.views, self.fusion = backbone, dim, views, fusion
        if views == "local":
            self.head = nn.Linear(dim, 2)
        elif fusion == "concat":
            self.head = nn.Linear(2 * dim, 2)
        else:
            self.gate = nn.Linear(2 * dim, dim)
            nn.init.zeros_(self.gate.bias)
            self.head = nn.Linear(dim, 2)
        self.last_gate: torch.Tensor | None = None

    def features(self, x: torch.Tensor) -> torch.Tensor:
        f = self.backbone(x)
        if f.ndim != 2 or f.shape[1] != self.dim:
            raise RuntimeError(f"backbone returned {tuple(f.shape)}, expected (N, {self.dim})")
        return f

    def forward(self, *xs: torch.Tensor) -> torch.Tensor:
        if self.views == "local":
            if len(xs) != 1:
                raise ValueError("local-only model takes the local view only")
            return self.head(self.features(xs[0]))
        if len(xs) != 2:
            raise ValueError("dual-view model takes (global, local)")
        g_x, l_x = xs
        if g_x.shape != l_x.shape:
            raise ValueError(f"view shapes differ: {tuple(g_x.shape)} vs {tuple(l_x.shape)}")
        n = g_x.shape[0]
        f = self.features(torch.cat([g_x, l_x], dim=0))  # shared weights, one forward
        f_g, f_l = f[:n], f[n:]
        both = torch.cat([f_g, f_l], dim=1)
        if self.fusion == "concat":
            return self.head(both)
        gate = torch.sigmoid(self.gate(both))
        self.last_gate = gate.detach()
        return self.head(gate * f_g + (1 - gate) * f_l)


def build_view_model(name: str, views: str, fusion: str | None = None, pretrained: bool = True) -> ViewModel:
    from src.models.backbones import build_feature_extractor

    backbone, dim = build_feature_extractor(name, pretrained=pretrained)
    return ViewModel(backbone, dim, views, fusion)


def gate_summary(gates: torch.Tensor) -> dict:
    """Summary of a (N, d) gate tensor: overall mean, per-sample mean spread, fraction favouring global."""
    g = gates.float()
    per_sample = g.mean(dim=1)
    return {"mean": float(g.mean()), "std": float(g.std()) if g.numel() > 1 else 0.0,
            "per_sample_mean_min": float(per_sample.min()), "per_sample_mean_max": float(per_sample.max()),
            "fraction_channels_gt_0_5": float((g > 0.5).float().mean()), "n": int(g.shape[0]), "d": int(g.shape[1])}
