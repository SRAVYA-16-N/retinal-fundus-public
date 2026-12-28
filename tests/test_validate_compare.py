"""CPU tests for the strict cross-run comparison in scripts/validate_data.py (no image data)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("cv2")
pytest.importorskip("yaml")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "validate_data.py"
spec = importlib.util.spec_from_file_location("validate_data", SCRIPT)
vd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vd)


def _items(n: int = 4) -> pd.DataFrame:
    return pd.DataFrame({"node_id": [f"a:{i}" for i in range(n)], "context": "eval/test",
                         "tensor_sha256": [f"h{i}" for i in range(n)], "tensor_mean": [str(0.1 * i) for i in range(n)],
                         "crop": ["0,0,10,10"] * n, "label": ["0"] * n})


def _reference(tmp: Path, items: pd.DataFrame) -> tuple[Path, Path]:
    src = tmp / "items.csv"
    items.to_csv(src, index=False)
    manifest = tmp / "manifest.csv"
    manifest.write_text("node_id\n", encoding="utf-8")
    vd.make_reference(src, tmp / "ref", manifest)
    return tmp / "ref" / "reference_items.csv", tmp / "ref" / "reference_info.json"


def test_reference_keeps_only_comparison_columns(tmp_path: Path) -> None:
    ref, info = _reference(tmp_path, _items())
    assert list(pd.read_csv(ref).columns) == list(vd.COMPARE_COLUMNS)  # no label/context/paths
    assert json.loads(info.read_text())["rows"] == 4


def test_identical_run_passes_with_info(tmp_path: Path) -> None:
    ref, info = _reference(tmp_path, _items())
    manifest_sha = vd.sha256_lf(tmp_path / "manifest.csv")
    out = vd.compare(_items(), ref, info, manifest_sha)
    assert out["passed"] and out["identical_tensors"] == 4 and out["missing_from_run"] == 0


@pytest.mark.parametrize("mutate", ["drop", "extra", "tensor", "crop", "duplicate"])
def test_any_difference_fails(tmp_path: Path, mutate: str) -> None:
    ref, _ = _reference(tmp_path, _items())
    run = _items()
    if mutate == "drop":
        run = run.iloc[1:]
    elif mutate == "extra":
        run = pd.concat([run, _items(5).iloc[[4]]])
    elif mutate == "tensor":
        run.loc[0, "tensor_sha256"] = "other"
    elif mutate == "crop":
        run.loc[0, "crop"] = "0,0,11,10"
    else:
        run = pd.concat([run, run.iloc[[0]]])
    assert not vd.compare(run, ref)["passed"]


def test_reference_info_must_match_file_and_manifest(tmp_path: Path) -> None:
    ref, info = _reference(tmp_path, _items())
    assert not vd.compare(_items(), ref, info, "different-manifest")["passed"]
    ref.write_text(ref.read_text() + "a:9,h9,0.9,\"0,0,1,1\"\n")
    assert not vd.compare(_items(), ref, info, vd.sha256_lf(tmp_path / "manifest.csv"))["passed"]
