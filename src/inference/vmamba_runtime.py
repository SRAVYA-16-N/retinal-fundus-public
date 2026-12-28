"""Load the project's VMamba-T for *inference* on CUDA or CPU without changing its architecture or weights.

VMamba (MzeroMiko/VMamba @ 2ed52ea, `classification/models/`) contains two custom operations:

- the selective scan (`csms6s.selective_scan_fn`): CUDA extension `selective_scan_cuda_oflex` when importable,
  otherwise VMamba's own pure-PyTorch reference `selective_scan_torch` (the function the wheel build checked the CUDA
  kernel against, max |diff| 2.9e-6 in fp32; BUILD_INFO.json);
- cross-scan / cross-merge (`csm_triton`): Triton kernels on CUDA tensors when Triton is installed, otherwise VMamba's
  own PyTorch `CrossScanF` / `CrossMergeF`.

Upstream has two CPU blockers that are *packaging* issues, not modelling choices:

1. `csm_triton.py` applies `@triton.jit` and evaluates `tl.constexpr` annotations at import time even after its own
   `import triton` failed (NameError without Triton). We load that file with inert `triton.jit` / `tl.constexpr`
   names injected into *its module namespace only*. Its own `WITH_TRITON` stays False, so no Triton kernel can run,
   and nothing else in the process sees a fake Triton (torch._dynamo checks for the real package).
2. `cross_scan_fn` / `cross_merge_fn` wrap even the PyTorch path in `torch.cuda.device(x.device)`, which raises for CPU
   tensors. We route non-CUDA tensors straight to the same `CrossScanF` / `CrossMergeF` autograd functions; CUDA
   tensors still go through the original functions.

The training-time guard in `src.models.backbones._build_vmamba` (refuse to train without the CUDA kernel) is unchanged:
this module is only used for inference, and it always reports which implementation actually ran.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

DEFAULT_CONSTRUCTOR = "vmamba_tiny_s1l8"


class VMambaUnavailable(RuntimeError):
    """VMamba cannot run in this environment (missing source, dependency or device)."""


@dataclass(frozen=True)
class VMambaRuntime:
    vmamba: types.ModuleType
    source_dir: Path
    device: torch.device
    selective_scan: str   # "cuda_oflex" | "torch_reference" | "torch_chunked" (src/inference/fast_scan.py)
    cross_scan: str       # "triton" | "torch_reference"

    @property
    def reference_ops(self) -> bool:
        return self.selective_scan != "cuda_oflex" or self.cross_scan == "torch_reference"

    def describe(self) -> dict:
        return {"selective_scan": self.selective_scan, "cross_scan": self.cross_scan,
                "source_dir": str(self.source_dir), "device": self.device.type}


def _models_dir(source_root: str | Path) -> Path:
    d = Path(source_root) / "classification" / "models"
    if not (d / "vmamba.py").is_file():
        raise VMambaUnavailable(f"VMamba source not found: {d / 'vmamba.py'} (set vmamba.source_root in "
                                f"configs/app.yaml or VMAMBA_ROOT)")
    return d


def _load_csm_triton(models_dir: Path) -> types.ModuleType:
    if "csm_triton" in sys.modules:
        return sys.modules["csm_triton"]
    spec = importlib.util.spec_from_file_location("csm_triton", models_dir / "csm_triton.py")
    mod = importlib.util.module_from_spec(spec)
    if importlib.util.find_spec("triton") is None:
        # Inert names so the module's import-time decorators/annotations evaluate (see module docstring, point 1).
        tl = types.SimpleNamespace(constexpr=object)
        mod.triton = types.SimpleNamespace(jit=lambda fn: fn, language=tl)
        mod.tl = tl
    sys.modules["csm_triton"] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop("csm_triton", None)
        raise
    return mod


def load_runtime(source_root: str | Path, device: torch.device, cpu_scan: str = "reference") -> VMambaRuntime:
    """Import VMamba's modules and make its custom ops safe for `device`.

    cpu_scan (only used when the CUDA selective scan is not running): "reference" = VMamba's own
    `selective_scan_torch`; "chunked" = the same recurrence computed in chunks (src/inference/fast_scan.py).
    """
    if cpu_scan not in ("reference", "chunked"):
        raise ValueError("cpu_scan must be 'reference' or 'chunked'")
    models_dir = _models_dir(source_root)
    for dep in ("timm", "fvcore", "einops"):
        if importlib.util.find_spec(dep) is None:
            raise VMambaUnavailable(f"VMamba needs the Python package {dep!r} (pip install {dep})")
    import timm  # noqa: F401  - imported before VMamba so timm's own lazy imports are settled

    if str(models_dir) not in sys.path:
        sys.path.insert(0, str(models_dir))
    csm = _load_csm_triton(models_dir)
    import csms6s  # type: ignore[import-not-found]
    import vmamba  # type: ignore[import-not-found]

    if not getattr(vmamba, "_fgs_cpu_safe", False):
        orig_scan, orig_merge = vmamba.cross_scan_fn, vmamba.cross_merge_fn

        def cross_scan_fn(x, in_channel_first=True, out_channel_first=True, one_by_one=False, scans=0, force_torch=False):
            if x.is_cuda:
                return orig_scan(x, in_channel_first, out_channel_first, one_by_one, scans, force_torch)
            return csm.CrossScanF.apply(x, in_channel_first, out_channel_first, one_by_one, scans)

        def cross_merge_fn(y, in_channel_first=True, out_channel_first=True, one_by_one=False, scans=0, force_torch=False):
            if y.is_cuda:
                return orig_merge(y, in_channel_first, out_channel_first, one_by_one, scans, force_torch)
            return csm.CrossMergeF.apply(y, in_channel_first, out_channel_first, one_by_one, scans)

        vmamba.cross_scan_fn, vmamba.cross_merge_fn = cross_scan_fn, cross_merge_fn
        vmamba._fgs_cpu_safe = True

    has_cuda_scan = bool(csms6s.WITH_SELECTIVESCAN_OFLEX or csms6s.WITH_SELECTIVESCAN_CORE
                         or csms6s.WITH_SELECTIVESCAN_MAMBA)
    if device.type != "cuda" and has_cuda_scan:
        # The CUDA selective-scan extension cannot take CPU tensors; selective_scan_fn reads these flags per call.
        csms6s.WITH_SELECTIVESCAN_OFLEX = csms6s.WITH_SELECTIVESCAN_CORE = csms6s.WITH_SELECTIVESCAN_MAMBA = False
        has_cuda_scan = False
    # selective_scan_fn looks `selective_scan_torch` up in csms6s at every call, so the choice is made here.
    if not hasattr(csms6s, "_fgs_reference_scan"):
        csms6s._fgs_reference_scan = csms6s.selective_scan_torch
    if cpu_scan == "chunked":
        from src.inference.fast_scan import selective_scan_chunked

        csms6s.selective_scan_torch = selective_scan_chunked
    else:
        csms6s.selective_scan_torch = csms6s._fgs_reference_scan
    cuda_scan = device.type == "cuda" and csms6s.WITH_SELECTIVESCAN_OFLEX
    return VMambaRuntime(
        vmamba=vmamba, source_dir=models_dir, device=device,
        selective_scan="cuda_oflex" if cuda_scan else ("torch_chunked" if cpu_scan == "chunked" else "torch_reference"),
        cross_scan="triton" if (device.type == "cuda" and csm.WITH_TRITON) else "torch_reference")


def build_model(runtime: VMambaRuntime, constructor: str = DEFAULT_CONSTRUCTOR, num_classes: int = 2) -> nn.Module:
    """The upstream constructor (1000-class head, as at fine-tuning time) with the project's 2-class head.

    Mirrors src.models.backbones._build_vmamba except that ImageNet weights are not loaded: the fine-tuned checkpoint
    supplies every parameter and is loaded with strict=True by the caller.
    """
    ctor = getattr(runtime.vmamba, constructor, None)
    if ctor is None:
        raise VMambaUnavailable(f"constructor {constructor!r} not found in vmamba.py")
    model = ctor()
    head = getattr(getattr(model, "classifier", None), "head", None)
    if not isinstance(head, nn.Linear):
        raise VMambaUnavailable("expected model.classifier.head to be nn.Linear")
    model.classifier.head = nn.Linear(head.in_features, num_classes)
    return model
