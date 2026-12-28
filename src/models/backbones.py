"""Backbone registry for the six compared classifiers.

timm models are built by name. VMamba-T is not a pip package: its source tree and
pretrained checkpoint come from the private `mamba-wheels` Kaggle dataset, located
through environment variables set by kaggle/run.ipynb:

    VMAMBA_ROOT         directory containing the VMamba `classification/` package
    VMAMBA_WEIGHTS      path to the VMamba-T ImageNet-1k checkpoint (.pth)
    VMAMBA_CONSTRUCTOR  constructor name in vmamba.py (default: vmamba_tiny_s1l8)

Pretraining is not identical across models: ViT-S/16 uses the AugReg weights
pretrained on ImageNet-21k and fine-tuned on ImageNet-1k at 384 (timm provides no
ImageNet-1k-only ViT-S/16 at 384). All other backbones are ImageNet-1k only. Report
this difference wherever ViT-S/16 results are compared.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
from torch import nn

INPUT_SIZE = 384

# Project name -> timm model id (architecture.pretrained_tag). 384-native variants where
# timm provides them; the convolutional / MambaOut models are size-agnostic.
TIMM_MODELS: dict[str, str] = {
    "resnet50": "resnet50.a1_in1k",
    "convnext_t": "convnext_tiny.fb_in1k",
    "vit_s16": "vit_small_patch16_384.augreg_in21k_ft_in1k",  # ImageNet-21k pretrain, see docstring
    "maxvit_t": "maxvit_tiny_tf_384.in1k",
    "mambaout_t": "mambaout_tiny.in1k",
}

PRETRAINING: dict[str, str] = {
    "resnet50": "ImageNet-1k",
    "convnext_t": "ImageNet-1k",
    "vit_s16": "ImageNet-21k -> ImageNet-1k (AugReg)",
    "maxvit_t": "ImageNet-1k",
    "mambaout_t": "ImageNet-1k",
    "vmamba_t": "ImageNet-1k",
}

VMAMBA_CONSTRUCTOR_ENV = "VMAMBA_CONSTRUCTOR"
DEFAULT_VMAMBA_CONSTRUCTOR = "vmamba_tiny_s1l8"

MODEL_NAMES: tuple[str, ...] = (*TIMM_MODELS, "vmamba_t")


def build_backbone(name: str, num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """Build a classifier with a fresh `num_classes` head."""
    if name in TIMM_MODELS:
        import timm

        return timm.create_model(TIMM_MODELS[name], pretrained=pretrained, num_classes=num_classes)
    if name == "vmamba_t":
        return _build_vmamba(num_classes=num_classes, pretrained=pretrained)
    raise KeyError(f"unknown model {name!r}; expected one of {MODEL_NAMES}")


def import_vmamba_modules():
    """Import VMamba's `vmamba` and `csms6s` modules from VMAMBA_ROOT.

    vmamba.py falls back from relative to top-level imports, so adding its directory
    to sys.path is enough.
    """
    root = os.environ.get("VMAMBA_ROOT")
    if not root:
        raise RuntimeError("VMAMBA_ROOT is not set; run kaggle/run.ipynb setup cells first")
    models_dir = Path(root) / "classification" / "models"
    if not (models_dir / "vmamba.py").is_file():
        raise FileNotFoundError(f"vmamba.py not found under {models_dir}")
    if str(models_dir) not in sys.path:
        sys.path.insert(0, str(models_dir))
    import csms6s  # type: ignore[import-not-found]
    import vmamba  # type: ignore[import-not-found]

    return vmamba, csms6s


def _build_vmamba(num_classes: int, pretrained: bool) -> nn.Module:
    vmamba, csms6s = import_vmamba_modules()
    # csms6s silently falls back to a slow pure-torch scan when the CUDA extension is
    # missing; refuse to build so a smoke/training run cannot pass on the fallback.
    if not csms6s.WITH_SELECTIVESCAN_OFLEX:
        raise RuntimeError("selective_scan_cuda_oflex not importable; install the mamba-wheels wheel")
    ctor_name = os.environ.get(VMAMBA_CONSTRUCTOR_ENV, DEFAULT_VMAMBA_CONSTRUCTOR)
    ctor = getattr(vmamba, ctor_name, None)
    if ctor is None:
        available = sorted(n for n in dir(vmamba) if n.startswith("vmamba_"))
        raise AttributeError(f"{ctor_name!r} not in vmamba.py; available: {available}")
    # Upstream constructors take only `channel_first` and build the 1000-class head,
    # which matches the checkpoint exactly; the head is replaced only after a strict load.
    model = ctor()
    if pretrained:
        _load_vmamba_weights(model)
    _reset_vmamba_head(model, num_classes)
    return model


def _load_vmamba_weights(model: nn.Module) -> None:
    path = os.environ.get("VMAMBA_WEIGHTS")
    if not path or not Path(path).is_file():
        raise FileNotFoundError(f"VMAMBA_WEIGHTS not set or missing: {path!r}")
    # weights_only=False: upstream checkpoints also store training config objects.
    # The file's SHA-256 is verified against BUILD_INFO.json before use (kaggle/run.ipynb).
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)


def _reset_vmamba_head(model: nn.Module, num_classes: int) -> None:
    head = getattr(getattr(model, "classifier", None), "head", None)
    if not isinstance(head, nn.Linear):
        raise RuntimeError("expected model.classifier.head to be nn.Linear in VMamba")
    model.classifier.head = nn.Linear(head.in_features, num_classes)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def build_feature_extractor(name: str, pretrained: bool = True) -> tuple[nn.Module, int]:
    """Backbone returning pooled features (no classification head): (module, feature dim).

    timm models: `num_classes=0` (timm's own global pooling). VMamba: the upstream classifier's
    norm/pool are kept and only the final linear head becomes Identity (after the strict checkpoint
    load in `_build_vmamba`).
    """
    if name in TIMM_MODELS:
        import timm

        m = timm.create_model(TIMM_MODELS[name], pretrained=pretrained, num_classes=0)
        # Models with an MLP head (MambaOut) emit pre-logits of size head_hidden_size, not num_features.
        return m, int(getattr(m, "head_hidden_size", None) or m.num_features)
    if name == "vmamba_t":
        m = _build_vmamba(num_classes=2, pretrained=pretrained)
        dim = m.classifier.head.in_features
        m.classifier.head = nn.Identity()
        return m, int(dim)
    raise KeyError(f"unknown model {name!r}; expected one of {MODEL_NAMES}")
