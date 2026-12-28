"""Checkpoint 3 report generator on synthetic predictions (random probabilities on real manifest node ids)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
REPO = Path(__file__).resolve().parents[1]
SYNTH = REPO / "tests" / "fixtures" / "make_c3_synthetic.py"


def test_reports_regenerate_from_saved_files_with_logged_access(tmp_path: Path) -> None:
    subprocess.run([sys.executable, str(SYNTH), str(tmp_path), str(REPO)], check=True, cwd=REPO)
    sys.path.insert(0, str(REPO / "scripts"))
    import make_c3_reports as R

    args = ["--c2-runs", str(tmp_path / "c2_runs"), "--session-c", str(tmp_path / "sc"), "--papila-localizer",
            str(tmp_path), "--log-root", str(tmp_path / "log"), "--out", str(tmp_path / "out"), "--bootstrap", "20"]
    from src.predict import TestLockError

    with pytest.raises(TestLockError, match="--final"):
        R.main(args)
    assert not (tmp_path / "log" / "final_log.txt").exists()
    assert R.main(["--final", *args]) == 0
    log = [json.loads(l) for l in (tmp_path / "log" / "final_log.txt").read_text().splitlines()]
    assert len(log) == 5 and all(e["action"] == "evaluate" for e in log)
    out = tmp_path / "out"
    for f in ("external_generalization.md", "calibration.md", "xai_evaluation.md", "localizer_papila.md",
              "error_analysis.md", "title_decision.md", "metrics.json", "figures/transfer_matrix.png",
              "figures/reliability.png", "figures/risk_coverage.png", "figures/roc_external.png"):
        assert (out / f).exists(), f
    m = json.loads((out / "metrics.json").read_text())
    tm = m["transfer_matrix"]["vmamba_t"]
    assert set(tm) == {"Chaksu", "PAPILA", "ACRIMA", "RIM-ONE-DL"} and all(len(v) == 4 for v in tm.values())
    cal = m["calibration"]["vmamba_t"]
    assert cal["fit"]["temperature"] > 0 and set(cal["targets"]) == {"chaksu", "papila", "acrima", "rimone_dl"}
    assert set(m["title_rule"]) >= {"confidence_aware", "explainable"}
    assert m["evaluations"]["vmamba_t"]["chaksu"]["papila"]["ensemble"]["n"] == 62
