"""PAPILA expert contours -> per-expert binary masks (approved 2026-10-18, Checkpoint 3 decision D4).

Policy: each expert's optic-disc (OD) and optic-cup (OC) contour is rasterised separately; experts are never merged
or averaged and the source contour files are never modified. Coordinate convention follows the dataset's own helper
(`HelpCode/utils.py`: `skimage.draw.polygon(c[:, 1], c[:, 0])`): column 0 = x (image column), column 1 = y (image
row), values used as given (no 1-based shift). A pixel (row r, column c) is inside when the point (x = c, y = r) lies
inside the closed polygon (matplotlib `Path.contains_points`, integer pixel coordinates, as skimage does); pixels exactly
on the boundary may differ by one from skimage, which is not installed in this environment.

Alignment checks (label-independent): all points inside the image; cup inside disc per expert; disc mean brightness
above its surrounding ring; inter-expert Dice. They are reported, never used to edit contours.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

EXPERTS = ("exp1", "exp2")
STRUCTURES = {"od": "od_contour", "oc": "oc_contour"}


def load_contour(path: Path | str) -> np.ndarray:
    pts = np.loadtxt(path, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        raise ValueError(f"{path}: expected >= 3 rows of (x, y), got shape {pts.shape}")
    return pts


def rasterise(points: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Binary mask (uint8, shape (H, W)) of the pixels whose integer coordinates lie inside the polygon."""
    from matplotlib.path import Path as MplPath

    h, w = shape
    x0, y0 = max(int(np.floor(points[:, 0].min())), 0), max(int(np.floor(points[:, 1].min())), 0)
    x1, y1 = min(int(np.ceil(points[:, 0].max())), w - 1), min(int(np.ceil(points[:, 1].max())), h - 1)
    mask = np.zeros((h, w), np.uint8)
    if x1 < x0 or y1 < y0:
        return mask
    ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    # closed=True makes matplotlib ignore the coordinates of the last vertex (it becomes the CLOSEPOLY marker),
    # so the first vertex is appended explicitly to keep every source point
    poly = MplPath(np.vstack([points, points[:1]]), closed=True)
    inside = poly.contains_points(np.c_[xs.ravel(), ys.ravel()])
    mask[y0:y1 + 1, x0:x1 + 1] = inside.reshape(xs.shape).astype(np.uint8)
    return mask


def expert_masks(row, roots, shape: tuple[int, int]) -> dict[str, dict[str, np.ndarray]]:
    """{expert: {"od": mask, "oc": mask}} for one PAPILA manifest row (native resolution)."""
    out = {}
    for e in EXPERTS:
        out[e] = {s: rasterise(load_contour(roots.resolve("papila", row[f"{col}_{e}"])), shape)
                  for s, col in STRUCTURES.items()}
    return out


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = int(a.sum()) + int(b.sum())
    return float(2 * np.logical_and(a, b).sum() / s) if s else float("nan")


def alignment_checks(image: np.ndarray, row, roots) -> dict:
    """Label-independent checks that the rasterised contours sit on the optic disc of this image."""
    import cv2

    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float64)
    rec = {"node_id": row["node_id"], "height": h, "width": w}
    masks = expert_masks(row, roots, (h, w))
    for e in EXPERTS:
        for s, col in STRUCTURES.items():
            pts = load_contour(roots.resolve("papila", row[f"{col}_{e}"]))
            rec[f"{s}_{e}_points_inside_image"] = bool((pts[:, 0] >= 0).all() and (pts[:, 0] <= w - 1).all()
                                                       and (pts[:, 1] >= 0).all() and (pts[:, 1] <= h - 1).all())
            rec[f"{s}_{e}_area_px"] = int(masks[e][s].sum())
        od, oc = masks[e]["od"].astype(bool), masks[e]["oc"].astype(bool)
        rec[f"cup_inside_disc_{e}"] = float(np.logical_and(oc, od).sum() / max(oc.sum(), 1))
        ring = cv2.dilate(od.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool) & ~od
        rec[f"disc_minus_ring_brightness_{e}"] = float(gray[od].mean() - gray[ring].mean()) if od.any() and ring.any() else float("nan")
    rec["od_dice_exp1_exp2"] = dice(masks["exp1"]["od"], masks["exp2"]["od"])
    rec["oc_dice_exp1_exp2"] = dice(masks["exp1"]["oc"], masks["exp2"]["oc"])
    return rec
