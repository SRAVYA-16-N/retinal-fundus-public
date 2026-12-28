"""PAPILA per-expert contour rasterisation (synthetic contours; real-data alignment is reported separately)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data import papila_contours as PC


def test_rasterise_square_follows_x_column_y_row_convention(tmp_path: Path) -> None:
    f = tmp_path / "c.txt"
    f.write_text("10 2\n15 2\n15 6\n10 6\n")  # x 10..15 (columns), y 2..6 (rows)
    m = PC.rasterise(PC.load_contour(f), (12, 20))
    rows, cols = np.nonzero(m)
    assert rows.min() >= 2 and rows.max() <= 6 and cols.min() >= 10 and cols.max() <= 15
    assert m[4, 12] == 1 and m[12 // 2, 3] == 0 and m.dtype == np.uint8 and m.shape == (12, 20)
    assert 15 <= m.sum() <= 30  # interior points of a 5 x 4 square (boundary may differ by one pixel)


def test_load_contour_rejects_malformed(tmp_path: Path) -> None:
    f = tmp_path / "bad.txt"
    f.write_text("1 2\n3 4\n")
    with pytest.raises(ValueError, match=">= 3 rows"):
        PC.load_contour(f)


def test_polygon_outside_image_gives_empty_mask() -> None:
    pts = np.array([[100.0, 100.0], [120.0, 100.0], [120.0, 120.0]])
    assert PC.rasterise(pts, (50, 50)).sum() == 0


def test_dice_and_experts_are_kept_separate() -> None:
    a = np.zeros((5, 5), np.uint8); a[1:3, 1:3] = 1
    b = np.zeros((5, 5), np.uint8); b[1:3, 1:4] = 1
    assert PC.dice(a, b) == pytest.approx(2 * 4 / (4 + 6))
    assert np.isnan(PC.dice(np.zeros((2, 2)), np.zeros((2, 2))))
    assert PC.EXPERTS == ("exp1", "exp2")  # never merged into a consensus here
