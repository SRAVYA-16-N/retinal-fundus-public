"""Checkpoint-input staging from an explicit run list, and checksum verification (CPU, fake runs)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import checkpoint_inputs as CI  # noqa: E402


def _run(root: Path, rid: str) -> None:
    d = root / rid
    d.mkdir(parents=True)
    for f in CI.RUN_FILES:
        (d / f).write_bytes(f"{rid}:{f}".encode())
    (d / "COMPLETE.json").write_text(json.dumps({"artifacts_sha256": {
        "best.pt": hashlib.sha256(f"{rid}:best.pt".encode()).hexdigest()}}))


def _localizer(d: Path) -> None:
    d.mkdir()
    for f in CI.LOCALIZER_FILES:
        (d / f).write_bytes(f.encode())
    (d / "COMPLETE.json").write_text(json.dumps({"best_pt_sha256": hashlib.sha256(b"best.pt").hexdigest()}))


def test_stage_runs_from_two_sources_then_verify_and_detect_tampering(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    _run(a, "r1"), _run(b, "r2"), _run(b, "r3")
    _localizer(tmp_path / "loc")
    sel = tmp_path / "sel.yaml"
    sel.write_text("status: frozen\npurpose: t\nruns: [r1, r2]\noracle_runs: [r2, r3]\n")
    out = tmp_path / "out"
    args = ["stage-runs", "--runs", str(sel), "--run-sources", str(a), str(b), "--localizer", str(tmp_path / "loc"),
            "--out", str(out), "--slug", "u/x", "--title", "x", "--source", "test"]
    assert CI.main(args) == 0
    m = json.loads((out / CI.MANIFEST).read_text())
    assert m["runs"] == ["r1", "r2", "r3"] and len(m["files"]) == len(CI.LOCALIZER_FILES) + 3 * len(CI.RUN_FILES)
    assert json.loads((out / "dataset-metadata.json").read_text())["isPrivate"] is True
    assert CI.main(["verify", str(out)]) == 0
    (out / "runs" / "r2" / "best.pt").write_bytes(b"tampered")
    assert CI.main(["verify", str(out)]) == 1
    with pytest.raises(SystemExit, match="not empty"):
        CI.main(args)


def test_stage_runs_refuses_ambiguous_or_missing_runs(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    _run(a, "r1"), _run(b, "r1")
    _localizer(tmp_path / "loc")
    sel = tmp_path / "sel.yaml"
    sel.write_text("status: frozen\npurpose: t\nruns: [r1]\n")
    base = ["stage-runs", "--runs", str(sel), "--localizer", str(tmp_path / "loc"), "--slug", "u/x", "--title", "x",
            "--source", "t"]
    with pytest.raises(SystemExit, match="found in 2"):
        CI.main(base + ["--run-sources", str(a), str(b), "--out", str(tmp_path / "o1")])
    sel.write_text("status: frozen\npurpose: t\nruns: [missing]\n")
    with pytest.raises(SystemExit, match="found in 0"):
        CI.main(base + ["--run-sources", str(a), "--out", str(tmp_path / "o2")])
