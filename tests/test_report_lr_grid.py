"""LR-grid selection rule: diverged cells are reported but neither selectable nor blocking (CPU, no runs)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import report_lr_grid as R  # noqa: E402


def _df(rows):
    return pd.DataFrame([dict(model=m, lr=lr, status=st, run_id=f"{m}_{lr:g}", best_val_auc=auc)
                         for m, lr, st, auc in rows])


def test_diverged_cell_does_not_block_and_is_never_chosen() -> None:
    c = R.choose(_df([("m", 1e-4, "complete", 0.90), ("m", 3e-4, "complete", 0.80), ("m", 1e-3, "diverged", None)]))
    assert c["m"]["chosen_lr"] == 1e-4 and "diverged, not selectable: 0.001" in c["m"]["reason"]


def test_other_incomplete_cells_still_block() -> None:
    c = R.choose(_df([("m", 1e-4, "complete", 0.90), ("m", 1e-3, "incomplete", None)]))
    assert c["m"]["chosen_lr"] is None and c["m"]["reason"].startswith("incomplete grid")
    c = R.choose(_df([("m", 1e-4, "diverged", None), ("m", 1e-3, "diverged", None)]))
    assert c["m"]["chosen_lr"] is None and c["m"]["reason"] == "every cell diverged"


def test_tie_goes_to_lower_lr() -> None:
    c = R.choose(_df([("m", 3e-4, "complete", 0.9), ("m", 1e-4, "complete", 0.9)]))
    assert c["m"]["chosen_lr"] == 1e-4


def test_divergence_reads_latest_failure_record(tmp_path: Path) -> None:
    assert R.divergence(tmp_path) is None
    (tmp_path / "FAILED_20261016T070000.json").write_text(json.dumps({"error": "RuntimeError('CUDA out of memory')"}))
    assert R.divergence(tmp_path) is None  # not divergence -> still blocks
    (tmp_path / "FAILED_20261016T080000.json").write_text(
        json.dumps({"error": "FloatingPointError('non-finite training loss')"}))
    assert R.divergence(tmp_path) == R.DIVERGED_ERROR
    (tmp_path / "FAILED_20261016T090000.json").write_text(
        json.dumps({"error": "FloatingPointError('26 consecutive AMP-skipped steps')"}))
    assert R.divergence(tmp_path) is None  # the AMP-skip abort is not covered by the divergence rule
