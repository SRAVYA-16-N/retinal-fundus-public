"""Source-reconciliation tests: parsers rebuild the committed canonical manifests from the
original source files. Skipped (not passed) when the local source data is not available."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("openpyxl")

from src.data.build_manifest import canonical_path
from src.data.parsers import PARSERS
from src.data.paths import PathResolutionError, load_data_roots

try:
    ROOTS = load_data_roots("local")
    ROOTS.check_roots()
    HAVE_DATA = True
except (PathResolutionError, OSError):
    HAVE_DATA = False

pytestmark = pytest.mark.skipif(not HAVE_DATA, reason="local source datasets not available")

# Chaksu: identical content; the canonical file orders 3 Bosch-Train rows differently
# (P1_Image1, P1_Image2 before P10_Image1); the parser keeps source-CSV order.
EXPECTED_ORDER_ONLY = {"chaksu"}


@pytest.mark.parametrize("dataset", list(PARSERS))
def test_parser_reproduces_canonical_manifest(dataset: str) -> None:
    regen = PARSERS[dataset](ROOTS.root(dataset)).astype(str)
    canon = pd.read_csv(canonical_path(dataset), dtype=str, keep_default_na=False)
    assert list(regen.columns) == list(canon.columns)
    assert regen.image_id.is_unique and len(regen) == len(canon)
    a = canon.set_index("image_id").sort_index()
    b = regen.set_index("image_id").sort_index()
    assert a.index.equals(b.index)
    pd.testing.assert_frame_equal(a, b)
    if dataset in EXPECTED_ORDER_ONLY:
        moved = [i for i, (x, y) in enumerate(zip(canon.image_id, regen.image_id)) if x != y]
        assert len(moved) == 3
    else:
        assert canon.image_id.tolist() == regen.image_id.tolist()


def test_expected_source_counts() -> None:
    counts = {d: len(PARSERS[d](ROOTS.root(d))) for d in ("acrima", "origa", "papila", "rimone_dl")}
    assert counts == {"acrima": 705, "origa": 650, "papila": 488, "rimone_dl": 485}


def test_source_files_unchanged_by_parsing(tmp_path: Path) -> None:
    root = ROOTS.root("acrima")
    before = {p: p.stat().st_mtime_ns for p in (root / "Database").rglob("*") if p.is_file()}
    PARSERS["acrima"](root)
    after = {p: p.stat().st_mtime_ns for p in (root / "Database").rglob("*") if p.is_file()}
    assert before == after
