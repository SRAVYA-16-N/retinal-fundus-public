"""Smoke test: every compared model trains at 384x384, batch 4, fp16 AMP.

Locally (CPU) the GPU tests skip. On Kaggle, run.ipynb sets SMOKE_REQUIRE_GPU=1,
which turns a missing dependency, GPU or build info into a failure instead of a skip,
so the smoke report cannot show PASS without a real GPU run.

When SMOKE_RESULTS is set, JSON lines are appended to that file: one "env" row and one
"model" row per passing model, read by scripts/make_smoke_report.py.
"""

from __future__ import annotations

import gc
import json
import os
import time

import pytest

REQUIRE_GPU = os.environ.get("SMOKE_REQUIRE_GPU") == "1"

if REQUIRE_GPU:
    import timm  # noqa: F401  (ImportError must fail the run, not skip it)
    import torch
else:
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")

from src.env_info import build_info, build_mismatches, collect_env
from src.models.backbones import (
    INPUT_SIZE,
    MODEL_NAMES,
    PRETRAINING,
    TIMM_MODELS,
    build_backbone,
    count_parameters,
)

BATCH = 4
TIMED_STEPS = 5
WARMUP_STEPS = 2
MIN_GRAD_COVERAGE = 0.9  # fraction of trainable tensors that must receive a non-zero gradient


def _skip_or_fail(reason: str) -> None:
    if REQUIRE_GPU:
        pytest.fail(f"SMOKE_REQUIRE_GPU=1 but {reason}")
    pytest.skip(reason)


def _need_cuda() -> None:
    if not torch.cuda.is_available():
        _skip_or_fail("CUDA is not available")


def _release_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def test_timm_pretrained_tags_exist() -> None:
    import timm

    available = set(timm.list_pretrained())
    missing = [tid for tid in TIMM_MODELS.values() if tid not in available]
    assert not missing, f"timm {timm.__version__} has no pretrained weights for: {missing}"


def test_environment_matches_build() -> None:
    """Runs inside the pytest process, i.e. after every dependency install."""
    _need_cuda()
    info = build_info()
    if info is None:
        _skip_or_fail("MAMBA_WHEELS_INFO is not set")
    env = collect_env()
    mismatches = build_mismatches(env, info)
    assert not mismatches, f"mamba-wheels (built, here) mismatch: {mismatches}"
    if REQUIRE_GPU:
        assert env["project_commit"], "PROJECT_COMMIT not set"
    _record({"kind": "env", **env})


def _train_step(model, images, labels, optimizer, scaler) -> tuple[float, bool]:
    """One AMP step; returns (loss, skipped). GradScaler lowers its scale iff it skipped the step."""
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        logits = model(images)
        loss = torch.nn.functional.cross_entropy(logits.float(), labels)
    scaler.scale(loss).backward()
    scale_before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    return loss.item(), scaler.get_scale() < scale_before


def _check_gradients(model, images, labels) -> float:
    """One unscaled fp16-autocast backward; every gradient finite, most parameters reached."""
    model.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        loss = torch.nn.functional.cross_entropy(model(images).float(), labels)
    loss.backward()
    assert torch.isfinite(loss), f"non-finite loss in gradient check: {loss.item()}"

    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    non_finite = [n for n, p in params if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not non_finite, f"non-finite gradients in {non_finite[:5]}"
    reached = {n for n, p in params if p.grad is not None and p.grad.abs().sum() > 0}
    coverage = len(reached) / len(params)
    unreached = [n for n, _ in params if n not in reached]
    assert coverage >= MIN_GRAD_COVERAGE, f"only {coverage:.0%} of parameters got gradients; e.g. {unreached[:5]}"
    return coverage


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_forward_backward_fp16(name: str) -> None:
    _need_cuda()
    model = optimizer = scaler = images = labels = before = None
    try:
        device = torch.device("cuda")
        torch.manual_seed(0)
        model = build_backbone(name, num_classes=2, pretrained=True).to(device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler("cuda")
        images = torch.randn(BATCH, 3, INPUT_SIZE, INPUT_SIZE, device=device)
        labels = torch.tensor([0, 1, 0, 1], device=device)

        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            out = model(images)
        assert out.shape == (BATCH, 2), f"expected 2-class logits, got {tuple(out.shape)}"
        del out

        warmup = [_train_step(model, images, labels, optimizer, scaler) for _ in range(WARMUP_STEPS)]
        # Snapshot on the CPU so the verification copy does not count towards GPU memory.
        before = {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters() if p.requires_grad}
        torch.cuda.synchronize()
        # Peak = allocations during the timed training steps only (model, optimizer state,
        # activations); excludes model loading, the snapshot and the gradient check below.
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        timed = [_train_step(model, images, labels, optimizer, scaler) for _ in range(TIMED_STEPS)]
        torch.cuda.synchronize()
        sec_per_step = (time.perf_counter() - start) / TIMED_STEPS
        peak = torch.cuda.max_memory_allocated()

        losses = [loss for loss, _ in warmup + timed]
        assert all(torch.isfinite(torch.tensor(losses))), f"non-finite loss: {losses}"
        timed_skipped = sum(skipped for _, skipped in timed)
        assert timed_skipped < TIMED_STEPS, "GradScaler skipped every timed step: no optimizer update"
        changed = sum(
            not torch.equal(before[n], p.detach().cpu()) for n, p in model.named_parameters() if n in before
        )
        assert changed > 0, "no parameter changed after the timed optimizer steps"
        update_fraction = changed / len(before)
        before = None
        coverage = _check_gradients(model, images, labels)

        _record(
            {
                "kind": "model",
                "model": name,
                "pretraining": PRETRAINING[name],
                "params_m": round(count_parameters(model) / 1e6, 2),
                "peak_mem_timed_gib": round(peak / 2**30, 2),
                "sec_per_step": round(sec_per_step, 4),
                "grad_coverage": round(coverage, 3),
                "updated_fraction": round(update_fraction, 3),
                "amp_skipped_warmup": sum(skipped for _, skipped in warmup),
                "amp_skipped_timed": timed_skipped,
                "amp_final_scale": scaler.get_scale(),
                "batch": BATCH,
                "input_size": INPUT_SIZE,
                "final_loss": round(losses[-1], 4),
            }
        )
    finally:
        # Drop references before the frame is kept alive by a failure traceback.
        model = optimizer = scaler = images = labels = before = None
        _release_gpu()


@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_vmamba_scan_kernel_matches_torch(dtype: str) -> None:
    """The compiled oflex kernel must match VMamba's pure-torch scan (forward and gradients)."""
    _need_cuda()
    if not os.environ.get("VMAMBA_ROOT"):
        _skip_or_fail("VMAMBA_ROOT is not set")
    from src.models.backbones import import_vmamba_modules

    _, csms6s = import_vmamba_modules()
    assert csms6s.WITH_SELECTIVESCAN_OFLEX, "selective_scan_cuda_oflex not importable"

    itype = getattr(torch, dtype)
    tol = {"float32": 1e-3, "float16": 5e-2}[dtype]
    g = torch.Generator(device="cuda").manual_seed(0)
    b, k, c, n, length = 2, 4, 16, 8, 256
    kc = k * c
    inputs = {
        "u": torch.randn(b, kc, length, device="cuda", generator=g).to(itype),
        "delta": (0.5 * torch.randn(b, kc, length, device="cuda", generator=g)).to(itype),
        "A": -(0.5 + torch.rand(kc, n, device="cuda", generator=g)),
        "B": torch.randn(b, k, n, length, device="cuda", generator=g).to(itype),
        "C": torch.randn(b, k, n, length, device="cuda", generator=g).to(itype),
        "D": torch.randn(kc, device="cuda", generator=g),
        "delta_bias": 0.1 * torch.randn(kc, device="cuda", generator=g),
    }

    def run(backend: str):
        leaves = {key: v.clone().requires_grad_() for key, v in inputs.items()}
        out = csms6s.selective_scan_fn(**leaves, delta_softplus=True, oflex=True, backend=backend)
        out.float().sum().backward()
        return out.float().detach(), {key: v.grad.float() for key, v in leaves.items()}

    try:
        out_k, grads_k = run("oflex")
        out_t, grads_t = run("torch")
        assert torch.isfinite(out_k).all()
        torch.testing.assert_close(out_k, out_t, rtol=tol, atol=tol)
        for key in inputs:
            torch.testing.assert_close(grads_k[key], grads_t[key], rtol=tol, atol=tol, msg=f"grad {key}")
    finally:
        inputs = out_k = grads_k = out_t = grads_t = None
        _release_gpu()


def _record(row: dict) -> None:
    out = os.environ.get("SMOKE_RESULTS")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
