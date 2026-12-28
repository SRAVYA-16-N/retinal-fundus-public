"""Efficiency measurements for reports/efficiency.md (run on one Kaggle T4; not smoke timings).

    CUDA_VISIBLE_DEVICES=0 python scripts/efficiency.py --out /kaggle/working/efficiency.json \
        [--models resnet50 convnext_t vit_s16 maxvit_t mambaout_t vmamba_t] [--dual vmamba_t convnext_t mambaout_t]

Protocol (fixed):
- Model compute only: random 384x384 inputs already on the GPU; preprocessing and data loading are excluded.
- Inference: eval mode, torch.no_grad, fp16 autocast. Batch sizes 1 and 32. 10 warm-up iterations, then
  50 timed iterations bracketed by torch.cuda.synchronize(); images/second = batch x 50 / elapsed.
- Peak memory: torch.cuda.max_memory_allocated after reset, over the timed iterations (allocated, not reserved).
- Training step (reported separately): AdamW step with GradScaler at the micro-batch used in training
  (16; dual-view 8), 5 warm-up + 20 timed steps.
- MACs: fvcore FlopCountAnalysis at batch 1 in fp32 on CPU-side tracing (fvcore counts one multiply-add as one
  "flop", i.e. MACs). Operators fvcore cannot count are listed; MACs are then a lower bound.
- Out-of-memory: recorded as "OOM" for that setting, never silently skipped.
Dual-view models process two views per image (2N images per forward); their numbers are per image pair.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

SIZE = 384


def build(name: str, dual: bool):
    if dual:
        from src.models.dual_view import build_view_model

        return build_view_model(name, views="dual", fusion="gate", pretrained=False)
    from src.models.backbones import build_backbone

    return build_backbone(name, num_classes=2, pretrained=False)


def forward(model, x, dual):
    return model(x, x) if dual else model(x)


def macs(model, dual) -> dict:
    try:
        from fvcore.nn import FlopCountAnalysis

        x = torch.randn(1, 3, SIZE, SIZE, device=next(model.parameters()).device)
        fca = FlopCountAnalysis(model, (x, x) if dual else (x,))
        fca.unsupported_ops_warnings(False)
        fca.uncalled_modules_warnings(False)
        total = fca.total()
        return {"gmacs": round(total / 1e9, 3), "unsupported_ops": dict(fca.unsupported_ops()),
                "lower_bound": bool(fca.unsupported_ops())}
    except Exception as e:  # noqa: BLE001
        return {"gmacs": None, "error": repr(e)[:300]}


@torch.no_grad()
def inference(model, dual, batch, device, warmup=10, iters=50) -> dict:
    try:
        x = torch.randn(batch, 3, SIZE, SIZE, device=device)
        model.eval()
        with torch.autocast("cuda", dtype=torch.float16):
            for _ in range(warmup):
                forward(model, x, dual)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            for _ in range(iters):
                forward(model, x, dual)
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return {"images_per_s": round(batch * iters / dt, 1), "ms_per_batch": round(1000 * dt / iters, 2),
                "peak_alloc_gib": round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 3)}
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"result": "OOM"}


def train_step(model, dual, batch, device, warmup=5, iters=20) -> dict:
    try:
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler("cuda")
        x = torch.randn(batch, 3, SIZE, SIZE, device=device)
        y = torch.randint(0, 2, (batch,), device=device)
        for i in range(warmup + iters):
            if i == warmup:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)
                t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = torch.nn.functional.cross_entropy(forward(model, x, dual).float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return {"batch": batch, "s_per_step": round(dt / iters, 4),
                "peak_alloc_gib": round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 3)}
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"batch": batch, "result": "OOM"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="*", default=["resnet50", "convnext_t", "vit_s16", "maxvit_t", "mambaout_t", "vmamba_t"])
    ap.add_argument("--dual", nargs="*", default=["vmamba_t", "convnext_t", "mambaout_t"])
    a = ap.parse_args(argv)
    device = torch.device("cuda:0")
    results = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "input": SIZE,
               "dtype": "fp16 autocast", "preprocessing_included": False, "models": {}}
    for name, dual in [(m, False) for m in a.models] + [(m, True) for m in a.dual]:
        key = f"{name}{'_dual_gate' if dual else ''}"
        model = build(name, dual).to(device)
        entry = {"params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 3), "dual_view": dual,
                 "macs_batch1": macs(model, dual),
                 "inference_b1": inference(model, dual, 1, device), "inference_b32": inference(model, dual, 32, device),
                 "train_step": train_step(model, dual, 8 if dual else 16, device)}
        results["models"][key] = entry
        print(key, json.dumps(entry), flush=True)
        del model
        torch.cuda.empty_cache()
    Path(a.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
