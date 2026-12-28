"""Model backends. A backend says exactly which network is served, on which device, with which implementation.

    ModelBackend
      ├── VMambaBackend     role = research               (default; the final A0 model)
      └── TimmBackend       role = development_fallback   (only when model_backend: maxvit_dev is chosen explicitly)

There is no automatic substitution: if VMamba cannot run, the engine reports it as unavailable with the reason.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field

import torch
from torch import nn


def resolve_device(pref: str) -> torch.device:
    cuda = torch.cuda.is_available()
    if pref == "cuda" and not cuda:
        raise RuntimeError("device: cuda was requested but CUDA is not available "
                           f"(torch {torch.__version__}, CUDA build: {torch.version.cuda or 'none'})")
    if pref == "cpu" or not cuda:
        return torch.device("cpu")
    return torch.device("cuda")


def cuda_report() -> dict:
    """What this machine offers for GPU inference (for the diagnostics panel)."""
    info = {"torch": torch.__version__, "torch_cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
            "gpus": []}
    if info["cuda_available"]:
        info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return info


@dataclass
class ModelBackend:
    key: str
    label: str
    role: str
    model: str
    runs: list[str]
    device: torch.device
    runtime: dict = field(default_factory=dict)

    @property
    def is_research_model(self) -> bool:
        return self.role == "research"

    def prepare(self) -> None:
        """Import whatever the network needs; raise with a user-readable reason if it cannot run here."""

    def build(self) -> nn.Module:
        raise NotImplementedError

    def autocast(self):
        """Research evaluation used fp16 autocast on CUDA (src/train.py evaluate); CPU runs in fp32."""
        return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.device.type == "cuda")


class VMambaBackend(ModelBackend):
    def __init__(self, cfg: dict, device: torch.device, spec: dict):
        super().__init__(key="vmamba", label=spec["label"], role=spec["role"], model=spec["model"],
                         runs=list(spec["runs"]), device=device)
        self.vcfg = cfg.get("vmamba", {})
        self._rt = None

    def prepare(self) -> None:
        from src.inference.vmamba_runtime import VMambaUnavailable, load_runtime

        rt = load_runtime(self.vcfg["source_root"], self.device, self.vcfg.get("cpu_scan", "reference"))
        if rt.reference_ops and not self.vcfg.get("allow_reference_ops", True):
            raise VMambaUnavailable("CUDA kernels are required (vmamba.allow_reference_ops is false) but are not "
                                    "available on this machine")
        self._rt = rt
        self.runtime = rt.describe() | {"constructor": self.vcfg.get("constructor", "vmamba_tiny_s1l8")}

    def build(self) -> nn.Module:
        from src.inference.vmamba_runtime import build_model

        return build_model(self._rt, self.vcfg.get("constructor", "vmamba_tiny_s1l8"))


class TimmBackend(ModelBackend):
    def __init__(self, key: str, device: torch.device, spec: dict):
        super().__init__(key=key, label=spec["label"], role=spec["role"], model=spec["model"],
                         runs=list(spec["runs"]), device=device)

    def prepare(self) -> None:
        if importlib.util.find_spec("timm") is None:
            raise RuntimeError("timm is not installed")
        self.runtime = {"implementation": "timm", "device": self.device.type}

    def build(self) -> nn.Module:
        from src.models.backbones import build_backbone

        return build_backbone(self.model, num_classes=2, pretrained=False)


def make_backend(cfg: dict) -> ModelBackend:
    key = cfg["model_backend"]
    spec = cfg["backends"][key]
    device = resolve_device(cfg.get("device", "auto"))
    if spec["model"] == "vmamba_t":
        return VMambaBackend(cfg, device, spec)
    return TimmBackend(key, device, spec)
