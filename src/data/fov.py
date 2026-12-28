"""Label-independent field-of-view (FOV) segmentation for full-fundus images.

Why: burned-in overlays (Remidio `Id`/`Date`/laterality/MRN text, Bosch corner marks) lie
outside the circular/elliptical retinal field. A plain "non-black bounding box" includes them,
so they set the crop and enter the model input (shortcut and privacy risk). This module finds
the retinal field from image intensity alone and returns a mask; pixels outside it are set to
black and the crop is the mask's bounding box.

Method (all parameters below are fixed constants, chosen on development data by inspection,
never from labels or test outcomes):
1. Work on a copy downscaled so the longer side is `WORK_SIDE` (512) px.
2. Foreground = 5x5 median-blurred max-channel intensity > `THRESHOLD` (5 / 255; the black
   background measures 0-4, dark Remidio peripheries reach 6-9, so 10 clipped real retina).
3. Morphological opening with an elliptical kernel of `OPEN_FRACTION` x longer side
   (about 15 px): removes text strokes and thin marks that are not attached to the field.
4. Connected components (8-connectivity). The candidate is the largest component; it must
   pass every plausibility check, in this order, otherwise the result is a *failure* (no
   silent guess); the first failing check names the failure:
   - no second component larger than `MAX_SECOND` x the candidate (ambiguous field);
   - area fraction of the image in [`MIN_AREA`, `MAX_AREA`];
   - solidity (area / convex-hull area) >= `MIN_SOLIDITY` (the field is convex);
   - hull width and height >= `MIN_EXTENT` of the image width/height;
   - hull centroid within `MAX_CENTRE_OFFSET` x diagonal of the image centre.
5. FOV mask = convex hull of the candidate (fills dark macula/vessel holes and camera
   notches), scaled to full resolution and dilated by `MARGIN_FRACTION` x longer side so the
   blurred field edge is not cut.
6. Diagnostics: residual foreground outside the mask (overlay material that was removed) and
   whether any of it touches the mask border (an overlay that may extend *into* the field
   cannot be removed by this method and is reported, not hidden).

Crop-domain datasets (ACRIMA, ORIGA, REFUGE2 crops, RIM-ONE-DL; `fov_type == "crop"`) are
optic-disc crops without a field boundary: no segmentation is attempted (status
`not_applicable_crop`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

WORK_SIDE = 512
THRESHOLD = 5
OPEN_FRACTION = 0.03
MIN_AREA = 0.30
MAX_AREA = 0.97
MIN_SOLIDITY = 0.90
MAX_CENTRE_OFFSET = 0.15
MIN_EXTENT = 0.50
MAX_SECOND = 0.05
MARGIN_FRACTION = 0.005
TOUCH_PX = 3  # at working scale: residual foreground this close to the mask "touches" it

PARAMETERS = dict(WORK_SIDE=WORK_SIDE, THRESHOLD=THRESHOLD, OPEN_FRACTION=OPEN_FRACTION, MIN_AREA=MIN_AREA,
                  MAX_AREA=MAX_AREA, MIN_SOLIDITY=MIN_SOLIDITY, MAX_CENTRE_OFFSET=MAX_CENTRE_OFFSET,
                  MIN_EXTENT=MIN_EXTENT, MAX_SECOND=MAX_SECOND, MARGIN_FRACTION=MARGIN_FRACTION,
                  TOUCH_PX=TOUCH_PX)


class FOVError(ValueError):
    """The retinal field could not be identified plausibly."""


@dataclass(frozen=True)
class FOVResult:
    status: str  # "ok" | "not_applicable_crop" | "failed:<reason>"
    box: tuple[int, int, int, int]  # x0, y0, x1 (exclusive), y1 (exclusive) at full resolution
    area_fraction: float  # mask area / image area
    solidity: float
    residual_fraction: float  # foreground outside the mask / image area (removed overlay material)
    residual_touches_fov: bool  # residual foreground adjacent to the field: possible in-field overlay

    def as_dict(self) -> dict:
        return asdict(self)


def _working(image: np.ndarray) -> tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    s = WORK_SIDE / max(h, w)
    gray = image.max(axis=2) if image.ndim == 3 else image
    small = cv2.resize(np.ascontiguousarray(gray), (max(1, round(w * s)), max(1, round(h * s))),
                       interpolation=cv2.INTER_AREA)
    return cv2.medianBlur(small.astype(np.uint8), 5), s


def segment_fov(image: np.ndarray) -> tuple[np.ndarray | None, FOVResult]:
    """Return (full-resolution uint8 mask 0/1 or None on failure, result)."""
    h, w = image.shape[:2]
    small, s = _working(image)
    sh, sw = small.shape
    fg = (small > THRESHOLD).astype(np.uint8)
    k = max(3, int(round(OPEN_FRACTION * max(sh, sw))) | 1)
    opened = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)

    def fail(reason: str, area: float = 0.0, solidity: float = 0.0) -> tuple[None, FOVResult]:
        return None, FOVResult(f"failed:{reason}", (0, 0, w, h), round(area, 4), round(solidity, 4), 0.0, False)

    if n <= 1:
        return fail("no_foreground")
    areas = stats[1:, cv2.CC_STAT_AREA]
    order = np.argsort(-areas)
    best = 1 + int(order[0])
    area = areas[order[0]] / (sh * sw)
    comp = (lab == best).astype(np.uint8)
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(np.vstack(contours))
    hull_area = cv2.contourArea(hull)
    solidity = float(comp.sum() / hull_area) if hull_area else 0.0
    if len(order) > 1 and areas[order[1]] > MAX_SECOND * areas[order[0]]:
        return fail("ambiguous_second_component", area, solidity)
    if not MIN_AREA <= area <= MAX_AREA:
        return fail("area_out_of_range", area, solidity)
    if solidity < MIN_SOLIDITY:
        return fail("not_convex", area, solidity)
    hx, hy, hw, hh = cv2.boundingRect(hull)
    if hw < MIN_EXTENT * sw or hh < MIN_EXTENT * sh:
        return fail("extent_too_small", area, solidity)
    m = cv2.moments(hull)
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    if np.hypot(cx - sw / 2, cy - sh / 2) > MAX_CENTRE_OFFSET * np.hypot(sw, sh):
        return fail("off_centre", area, solidity)

    # Full-resolution mask from the scaled hull, plus a small safety margin.
    full_hull = np.round(hull.astype(np.float64) / s).astype(np.int32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [full_hull], 1)
    margin = int(round(MARGIN_FRACTION * max(h, w)))
    if margin > 0:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1)))
    ys, xs = np.nonzero(mask)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

    # Diagnostics at working scale.
    small_mask = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
    residual = fg.astype(bool) & ~small_mask.astype(bool)
    near = cv2.dilate(small_mask, np.ones((2 * TOUCH_PX + 1, 2 * TOUCH_PX + 1), np.uint8)).astype(bool)
    ring = near & ~small_mask.astype(bool)
    touches = bool((residual & ring).sum() > 0)
    return mask, FOVResult("ok", box, round(float(mask.mean()), 4), round(solidity, 4),
                           round(float(residual.mean()), 5), touches)


def no_fov(image: np.ndarray) -> FOVResult:
    h, w = image.shape[:2]
    return FOVResult("not_applicable_crop", (0, 0, w, h), 1.0, 1.0, 0.0, False)
