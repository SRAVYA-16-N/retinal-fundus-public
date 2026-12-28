"""CPU tests for src/data/fov.py and src/data/transforms.py (numpy/OpenCV only; no torch)."""

from __future__ import annotations

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from src.data.fov import FOVError, segment_fov
from src.data.transforms import INPUT_SIZE, plan_geometry, plan_legacy_geometry, preprocess


def _fundus(h: int = 600, w: int = 800, overlay: bool = False, radius: float = 0.45,
            centre: tuple[float, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic fundus: black frame, bright circular field, small bright 'disc' (mask returned)."""
    img = np.zeros((h, w, 3), np.uint8)
    yy, xx = np.mgrid[:h, :w]
    cy, cx = centre or (h / 2, w / 2)
    fov = (yy - cy) ** 2 + (xx - cx) ** 2 < (min(h, w) * radius) ** 2
    img[fov] = (150, 80, 60)
    disc = (yy - cy) ** 2 + (xx - (cx + 100)) ** 2 < 30 ** 2
    img[disc] = (250, 220, 180)
    if overlay:  # burned-in white text in the top-left corner, outside the field
        cv2.putText(img, "Id: 123", (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(img, "OD", (5, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img, (disc * 255).astype(np.uint8)


def test_eval_is_deterministic_with_expected_shape_dtype_and_range() -> None:
    img, mask = _fundus()
    a, ma, ga, aug = preprocess(img, {"od": mask}, fov_type="full")
    b, mb, gb, _ = preprocess(img, {"od": mask}, fov_type="full")
    assert aug is None and a.shape == (3, INPUT_SIZE, INPUT_SIZE) and a.dtype == np.float32
    assert np.array_equal(a, b) and np.array_equal(ma["od"], mb["od"]) and ga == gb
    # ImageNet normalisation of [0, 1] values gives roughly [-2.2, 2.7].
    assert -2.2 < a.min() and a.max() < 2.7


def test_overlay_text_neither_sets_crop_nor_enters_input() -> None:
    clean, _ = _fundus()
    text, _ = _fundus(overlay=True)
    legacy = plan_legacy_geometry(text)
    assert (legacy.crop_x0, legacy.crop_y0) == (pytest.approx(5, abs=3), pytest.approx(5, abs=10))  # old bug
    g_clean, g_text = plan_geometry(clean, "full"), plan_geometry(text, "full")
    assert g_text == g_clean and g_text.fov_status == "ok" and g_text.fov_masked
    x_clean = preprocess(clean, fov_type="full")[0]
    x_text = preprocess(text, fov_type="full")[0]
    assert np.array_equal(x_clean, x_text)  # the text is gone from the model input
    _, res = segment_fov(text)
    assert res.residual_fraction > 0 and not res.residual_touches_fov


def test_clipped_edge_touching_field_is_kept() -> None:
    # Forus/PAPILA-like: the circle is cut by the top and bottom image edges.
    img, mask = _fundus(h=500, w=800, radius=0.6)
    g = plan_geometry(img, "full")
    assert g.fov_status == "ok" and g.crop_y0 == 0 and g.crop_y1 == 500
    _, m, _, _ = preprocess(img, {"od": mask}, fov_type="full")
    assert m["od"].sum() > 0


def test_geometry_roundtrip_and_mask_alignment() -> None:
    img, mask = _fundus()
    x, m, g, _ = preprocess(img, {"od": mask}, fov_type="full")
    assert set(np.unique(m["od"])) <= {0, 255}
    u, v = g.to_output(500.0, 300.0)
    assert g.to_original(u, v) == pytest.approx((500.0, 300.0))
    ys, xs = np.nonzero(m["od"])
    cu, cv = g.to_output(img.shape[1] / 2 + 100, img.shape[0] / 2)
    assert abs(xs.mean() - cu) < 2 and abs(ys.mean() - cv) < 2
    bright = x[0] > x[0].mean() + 2 * x[0].std()  # disc is the brightest region
    assert (m["od"][bright] > 0).mean() > 0.9


@pytest.mark.parametrize("case,reason", [
    ("black", "no_foreground"),
    ("tiny", "area_out_of_range"),
    ("two_fields", "ambiguous_second_component"),
    ("off_centre", "off_centre"),
])
def test_implausible_fields_fail_explicitly(case: str, reason: str) -> None:
    h, w = 600, 800
    if case == "black":
        img = np.zeros((h, w, 3), np.uint8)
    elif case == "tiny":
        img, _ = _fundus(radius=0.15)
    elif case == "two_fields":
        img = np.zeros((h, w, 3), np.uint8)
        cv2.circle(img, (220, 300), 200, (150, 80, 60), -1)
        cv2.circle(img, (620, 300), 170, (150, 80, 60), -1)
    else:
        img = np.zeros((h, 1000, 3), np.uint8)  # large field pushed against the left edge
        cv2.ellipse(img, (280, 300), (275, 290), 0, 0, 360, (150, 80, 60), -1)
    mask, res = segment_fov(img)
    assert mask is None and res.status == f"failed:{reason}"
    with pytest.raises(FOVError):
        preprocess(img, fov_type="full")
    _, _, g, _ = preprocess(img, fov_type="full", on_fov_failure="fallback")
    assert g.fov_status == f"failed:{reason}" and not g.fov_masked
    assert (g.crop_x0, g.crop_y0, g.crop_x1, g.crop_y1) == (0, 0, img.shape[1], img.shape[0])


def test_annotation_outside_field_is_an_error_not_silent_loss() -> None:
    img, _ = _fundus()
    outside = np.zeros(img.shape[:2], np.uint8)
    outside[5:20, 5:20] = 255  # corner, outside the circular field
    with pytest.raises(ValueError, match="outside the field"):
        preprocess(img, {"od": outside}, fov_type="full")
    # A single stray pixel on an otherwise valid disc mask is tolerated (annotation artefact).
    _, disc = _fundus()
    disc[3, 3] = 255
    _, m, _, _ = preprocess(img, {"od": disc}, fov_type="full")
    assert m["od"].sum() > 0


def test_crop_datasets_are_not_masked_or_cropped() -> None:
    img = np.full((300, 200, 3), 120, np.uint8)
    img[:20, :20] = 0  # dark corner must not trigger anything
    g = plan_geometry(img, "crop")
    assert (g.crop_x0, g.crop_y0, g.crop_x1, g.crop_y1) == (0, 0, 200, 300)
    assert g.pad_left == 50 and g.pad_top == 0 and g.fov_status == "not_applicable_crop" and not g.fov_masked
    with pytest.raises(ValueError, match="fov_type"):
        plan_geometry(img, "optic_disc_crop")


def test_training_augmentation_is_seeded_and_keeps_alignment() -> None:
    img, mask = _fundus()
    r1 = preprocess(img, {"od": mask}, fov_type="full", train=True, rng=np.random.default_rng(7))
    r2 = preprocess(img, {"od": mask}, fov_type="full", train=True, rng=np.random.default_rng(7))
    r3 = preprocess(img, {"od": mask}, fov_type="full", train=True, rng=np.random.default_rng(8))
    assert np.array_equal(r1[0], r2[0]) and r1[3] == r2[3] and r1[3] != r3[3]
    x, m = r1[0], r1[1]["od"]
    assert set(np.unique(m)) <= {0, 255}
    bright = x[0] > x[0].mean() + 2 * x[0].std()
    assert (m[bright] > 0).mean() > 0.8
    with pytest.raises(ValueError, match="Generator"):
        preprocess(img, fov_type="full", train=True)


def test_mismatched_mask_size_rejected() -> None:
    img, mask = _fundus()
    with pytest.raises(ValueError, match="does not match"):
        preprocess(img, {"od": mask[:-1]}, fov_type="full")
