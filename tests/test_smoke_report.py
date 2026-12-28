"""Regression tests: scripts/make_smoke_report.py must never report PASS unless every
required smoke test passed with its outputs recorded. CPU-only, standard library only."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "make_smoke_report", Path(__file__).resolve().parents[1] / "scripts" / "make_smoke_report.py"
)
report = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(report)

ENV_ROW = {"kind": "env", "gpu": "Tesla T4", "gpu_count": 2, "arch": "sm_75", "python": "3.11.0",
           "torch": "2.x", "packages": {}, "project_commit": "a" * 40, "vmamba_commit": "b" * 40}


def _model_row(model: str) -> dict:
    return {"kind": "model", "model": model, "pretraining": "ImageNet-1k", "params_m": 1.0,
            "peak_mem_timed_gib": 1.0, "sec_per_step": 0.1, "updated_fraction": 1.0, "grad_coverage": 1.0,
            "amp_skipped_warmup": 0, "amp_skipped_timed": 0}


def _write(tmp: Path, outcomes: dict[str, str], rows: list[dict]) -> tuple[Path, Path]:
    """outcomes: test name -> 'passed' | 'failure' | 'error' | 'skipped'."""
    cases = []
    for name, status in outcomes.items():
        inner = "" if status == "passed" else f'<{status} message="{status} reason"/>'
        cases.append(f'<testcase classname="tests.test_models_smoke" name="{name}">{inner}</testcase>')
    junit = tmp / "junit.xml"
    junit.write_text(f"<testsuites><testsuite>{''.join(cases)}</testsuite></testsuites>", encoding="utf-8")
    results = tmp / "results.jsonl"
    results.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return results, junit


def _all_passed() -> tuple[dict[str, str], list[dict]]:
    outcomes = {t: "passed" for t in report.REQUIRED_TESTS}
    rows = [ENV_ROW, *(_model_row(m) for m in report.EXPECTED_MODELS)]
    return outcomes, rows


def _ok(tmp: Path, outcomes: dict[str, str], rows: list[dict]) -> bool:
    ok, _ = report.render(*_write(tmp, outcomes, rows))
    return ok


def test_required_tests_cover_every_check() -> None:
    assert "test_timm_pretrained_tags_exist" in report.REQUIRED_TESTS
    assert "test_environment_matches_build" in report.REQUIRED_TESTS
    assert len(report.REQUIRED_TESTS) == 2 + 6 + 2


def test_everything_passed_is_pass(tmp_path: Path) -> None:
    assert _ok(tmp_path, *_all_passed())


def test_each_required_test_failing_skipped_or_missing_fails(tmp_path: Path) -> None:
    for test in report.REQUIRED_TESTS:
        for status in ("failure", "error", "skipped", None):
            outcomes, rows = _all_passed()
            if status is None:
                del outcomes[test]
            else:
                outcomes[test] = status
            assert not _ok(tmp_path, outcomes, rows), f"{test} {status or 'missing'} still reported PASS"


def test_timm_tag_failure_fails_overall(tmp_path: Path) -> None:
    outcomes, rows = _all_passed()
    outcomes["test_timm_pretrained_tags_exist"] = "failure"
    ok, lines = report.render(*_write(tmp_path, outcomes, rows))
    assert not ok
    assert "**Overall: FAIL**" in lines


def test_passed_model_without_metrics_row_fails(tmp_path: Path) -> None:
    outcomes, rows = _all_passed()
    rows = [r for r in rows if r.get("model") != "vmamba_t"]
    assert not _ok(tmp_path, outcomes, rows)


def test_missing_environment_row_fails(tmp_path: Path) -> None:
    outcomes, rows = _all_passed()
    assert not _ok(tmp_path, outcomes, rows[1:])


def test_stale_metrics_rows_with_skipped_tests_fail(tmp_path: Path) -> None:
    outcomes, rows = _all_passed()
    outcomes = {t: "skipped" for t in outcomes}
    assert not _ok(tmp_path, outcomes, rows)


def test_unexpected_failing_test_fails(tmp_path: Path) -> None:
    outcomes, rows = _all_passed()
    outcomes["tests.test_models_smoke"] = "error"  # e.g. collection error
    assert not _ok(tmp_path, outcomes, rows)


def test_missing_junit_fails(tmp_path: Path) -> None:
    outcomes, rows = _all_passed()
    results, junit = _write(tmp_path, outcomes, rows)
    junit.unlink()
    ok, _ = report.render(results, junit)
    assert not ok


def test_main_exit_codes(tmp_path: Path) -> None:
    results, junit = _write(tmp_path, *_all_passed())
    assert report.main(str(results), str(junit), str(tmp_path / "ok.md")) == 0
    outcomes, rows = _all_passed()
    outcomes["test_forward_backward_fp16[resnet50]"] = "failure"
    results, junit = _write(tmp_path, outcomes, rows)
    assert report.main(str(results), str(junit), str(tmp_path / "fail.md")) == 1
