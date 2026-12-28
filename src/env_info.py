"""Environment fingerprint recorded with every smoke/training output.

Commits come from environment variables set by kaggle/run.ipynb:
    PROJECT_COMMIT     full SHA of the Retinal-Fundus-Project checkout
    MAMBA_WHEELS_INFO  path to mamba-wheels BUILD_INFO.json (VMamba commit, build versions)
"""

from __future__ import annotations

import json
import os
import platform
from importlib import metadata

PACKAGES = ("torch", "torchvision", "timm", "numpy", "triton", "fvcore", "einops", "selective_scan", "pytest")


def package_versions(packages: tuple[str, ...] = PACKAGES) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def build_info() -> dict | None:
    path = os.environ.get("MAMBA_WHEELS_INFO")
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def collect_env() -> dict:
    """Python, package, CUDA/GPU versions and project/upstream commits."""
    import torch

    info = build_info() or {}
    env = {
        "python": platform.python_version(),
        "packages": package_versions(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "gpu": None,
        "arch": None,
        "gpu_count": torch.cuda.device_count(),
        "project_commit": os.environ.get("PROJECT_COMMIT"),
        "vmamba_commit": info.get("vmamba_commit"),
        "vmamba_checkpoint": info.get("checkpoint"),
        "mamba_wheels_built_utc": info.get("built_utc"),
    }
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
        env["arch"] = "sm_%d%d" % torch.cuda.get_device_capability(0)
    return env


def build_mismatches(env: dict, info: dict) -> dict[str, tuple]:
    """Keys whose build-time value differs from this process: {key: (built, here)}."""
    return {k: (info.get(k), env.get(k)) for k in ("python", "torch", "torch_cuda", "arch") if info.get(k) != env.get(k)}
