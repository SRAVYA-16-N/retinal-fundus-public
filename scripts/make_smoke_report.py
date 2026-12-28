"""Render reports/smoke_test.md from tests/test_models_smoke.py outputs.

Usage: python scripts/make_smoke_report.py <smoke_results.jsonl> <pytest_junit.xml> <out.md>

Overall PASS requires every test in REQUIRED_TESTS to be recorded by pytest as passed,
every model to have a metrics row, an environment row, and no other test to have
failed, errored or been skipped. Anything else exits with status 1.
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

EXPECTED_MODELS = ("resnet50", "convnext_t", "vit_s16", "maxvit_t", "mambaout_t", "vmamba_t")
KERNEL_DTYPES = ("float32", "float16")
REQUIRED_TESTS = (
    "test_timm_pretrained_tags_exist",
    "test_environment_matches_build",
    *(f"test_forward_backward_fp16[{m}]" for m in EXPECTED_MODELS),
    *(f"test_vmamba_scan_kernel_matches_torch[{d}]" for d in KERNEL_DTYPES),
)


def load_outcomes(junit_path: Path) -> dict[str, str]:
    """Map pytest test name -> 'passed' or 'FAILURE|ERROR|SKIPPED: message'."""
    outcomes: dict[str, str] = {}
    if not junit_path.is_file():
        return outcomes
    for case in ET.parse(junit_path).getroot().iter("testcase"):
        status = "passed"
        for tag in ("failure", "error", "skipped"):
            node = case.find(tag)
            if node is not None:
                msg = (node.get("message") or "").splitlines()
                status = f"{tag.upper()}: {msg[0][:200] if msg else ''}"
                break
        name = case.get("name", "")
        # A test can appear twice (e.g. call failure + teardown error); keep the worst.
        if outcomes.get(name, "passed") == "passed":
            outcomes[name] = status
    return outcomes


def load_rows(results_path: Path) -> tuple[dict | None, dict[str, dict]]:
    env, models = None, {}
    if results_path.is_file():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("kind") == "env":
                env = row
            elif row.get("kind") == "model":
                models[row["model"]] = row
    return env, models


def render(results_path: Path, junit_path: Path) -> tuple[bool, list[str]]:
    env, rows = load_rows(results_path)
    outcomes = load_outcomes(junit_path)
    problems: list[str] = []

    for test in REQUIRED_TESTS:
        status = outcomes.get(test, "MISSING")
        if status != "passed":
            problems.append(f"{test}: {status}")
    for test, status in outcomes.items():
        if test not in REQUIRED_TESTS and status != "passed":
            problems.append(f"{test} (unexpected): {status}")
    if not junit_path.is_file():
        problems.append(f"junit report not found: {junit_path}")
    if env is None:
        problems.append("no environment row recorded")
    for m in EXPECTED_MODELS:
        if outcomes.get(f"test_forward_backward_fp16[{m}]") == "passed" and m not in rows:
            problems.append(f"{m}: test passed but no metrics row")

    ok = not problems
    e = env or {}
    pk = e.get("packages", {})
    lines = [
        "# Smoke test: one training step per model on Kaggle",
        "",
        f"**Overall: {'PASS' if ok else 'FAIL'}**",
        "",
        f"- GPU: {e.get('gpu')} x{e.get('gpu_count')} ({e.get('arch')}); Python {e.get('python')}; "
        f"torch {e.get('torch')} (CUDA {e.get('torch_cuda')}, cuDNN {e.get('cudnn')})",
        f"- Packages: {', '.join(f'{k} {v}' for k, v in pk.items())}",
        f"- Project commit: {e.get('project_commit')}",
        f"- VMamba commit: {e.get('vmamba_commit')}; checkpoint {e.get('vmamba_checkpoint')}; "
        f"mamba-wheels built {e.get('mamba_wheels_built_utc')}",
        "",
        "Batch 4, 384x384, fp16 autocast + GradScaler, AdamW lr 1e-4; 2 warm-up + 5 timed steps on random "
        "tensors. Checks: 2-class logits, finite losses, at least one non-skipped timed step, parameters "
        "actually changed, and one unscaled backward with finite gradients reaching >= 90% of parameters. "
        "Peak memory = max GPU memory allocated during the 5 timed training steps only (model, optimizer "
        "state, activations); it excludes model loading and all verification work.",
        "",
        "| Model | Pretraining | Status | Params (M) | Peak mem, timed steps (GiB) | s/step | Params updated | "
        "Params with grad | AMP skipped (warm-up/timed) |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for m in EXPECTED_MODELS:
        status = outcomes.get(f"test_forward_backward_fp16[{m}]", "MISSING")
        r = rows.get(m)
        if status == "passed" and r:
            lines.append(
                f"| {m} | {r['pretraining']} | PASS | {r['params_m']} | {r['peak_mem_timed_gib']} | {r['sec_per_step']} "
                f"| {r['updated_fraction']:.0%} | {r['grad_coverage']:.0%} "
                f"| {r['amp_skipped_warmup']}/{r['amp_skipped_timed']} |"
            )
        else:
            lines.append(f"| {m} | | {status if status != 'passed' else 'NO METRICS ROW'} | | | | | | |")

    lines += ["", "Other required checks:", ""]
    for test in REQUIRED_TESTS:
        if not test.startswith("test_forward_backward_fp16["):
            status = outcomes.get(test, "MISSING")
            lines.append(f"- {test}: {'PASS' if status == 'passed' else status}")
    if problems:
        lines += ["", "Problems:", "", *(f"- {p}" for p in problems)]
    lines += [
        "",
        "Note: ViT-S/16 weights are ImageNet-21k pretrained (fine-tuned on ImageNet-1k); all other models "
        "are ImageNet-1k only. Random inputs only: this checks the environment, not accuracy.",
    ]
    return ok, lines


def main(results_path: str, junit_path: str, out_path: str) -> int:
    ok, lines = render(Path(results_path), Path(junit_path))
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
