"""Screening configuration: configs/app.yaml + environment overrides + protocol checks."""

from __future__ import annotations

import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "app.yaml"

ENV_OVERRIDES = {
    "MODEL_BACKEND": ("model_backend",),
    "MODEL_DEVICE": ("device",),
    "VMAMBA_ROOT": ("vmamba", "source_root"),
    "GLAUCOMA_CHECKPOINT_ROOT": ("checkpoint_root",),
}


class ConfigError(ValueError):
    pass


def load_config(path: Path = CONFIG, env: dict | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    env = os.environ if env is None else env
    for var, keys in ENV_OVERRIDES.items():
        if env.get(var):
            node = cfg
            for k in keys[:-1]:
                node = node.setdefault(k, {})
            node[keys[-1]] = env[var]
    validate(cfg)
    return cfg


def validate(cfg: dict) -> None:
    """Reject settings that would silently depart from the research pipeline."""
    from src.data.transforms import INPUT_SIZE

    backend = cfg.get("model_backend")
    if backend not in cfg.get("backends", {}):
        raise ConfigError(f"model_backend {backend!r} is not defined under `backends`")
    if cfg.get("device", "auto") not in ("auto", "cuda", "cpu"):
        raise ConfigError("device must be auto, cuda or cpu")
    if cfg.get("vmamba", {}).get("cpu_scan", "reference") not in ("reference", "chunked"):
        raise ConfigError("vmamba.cpu_scan must be reference or chunked")
    pre = cfg.get("preprocessing", {})
    if int(pre.get("input_size", INPUT_SIZE)) != INPUT_SIZE:
        raise ConfigError(f"preprocessing.input_size must be {INPUT_SIZE} (research protocol)")
    if pre.get("normalisation", "imagenet") != "imagenet":
        raise ConfigError("preprocessing.normalisation must be imagenet (research protocol)")
    if pre.get("on_fov_failure", "fallback") not in ("fallback", "raise"):
        raise ConfigError("preprocessing.on_fov_failure must be fallback or raise")
    if cfg.get("calibration", {}).get("ensemble", "mean_probability") != "mean_probability":
        raise ConfigError("calibration.ensemble must be mean_probability (research protocol)")
    for name, b in cfg["backends"].items():
        if b.get("role") not in ("research", "development_fallback"):
            raise ConfigError(f"backend {name}: role must be research or development_fallback")
        if not b.get("runs"):
            raise ConfigError(f"backend {name}: no ensemble runs listed")
