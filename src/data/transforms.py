"""Image/mask preprocessing (numpy + OpenCV; no torch dependency).

Evaluation pipeline (deterministic), identical for every model:
1. Field of view (src.data.fov):
   - `fov_type == "full"`: segment the retinal field (label-independent; see fov.py), set
     every pixel outside it to black (removes burned-in overlays such as Remidio Id/Date/MRN
     text) and crop to the field's bounding box. If segmentation fails the default is to raise
     `FOVError`; `on_fov_failure="fallback"` instead keeps the whole image unmasked and records
     `fov_status="failed:<reason>"` in the geometry, so failures are never silent.
   - `fov_type == "crop"` (optic-disc crop datasets): no masking and no crop.
   Annotation masks get the same crop/pad/resize but are not FOV-masked; `preprocess` raises if
   more than 0.1 % of an annotation lies outside the field (isolated stray pixels are tolerated).
2. Pad to square with black (0), centred, so the aspect ratio is preserved.
3. Resize to INPUT_SIZE × INPUT_SIZE (384): `INTER_AREA` when shrinking, `INTER_LINEAR` when
   enlarging for images; `INTER_NEAREST` for masks so binary values stay binary.
4. Scale to [0, 1], normalise with ImageNet mean/std, channels-first float32.

Every step is recorded in a `Geometry` so coordinates can be mapped between the original
image and the 384×384 model input (needed later for disc crops, the localizer and XAI).

Training-only augmentation (after step 3, same parameters for image and mask): horizontal
flip p = 0.5; rotation uniform in ±15°; mild random resized crop (area 0.85–1.0, aspect
0.9–1.1); mild colour jitter on the image only (brightness, contrast, saturation ±0.10).
Augmentation uses an explicit `numpy.random.Generator`, so it is reproducible per seed.
PAPILA contours are not rasterised here (no approved rasterisation/expert policy yet).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from src.data.fov import FOVError, no_fov, segment_fov

INPUT_SIZE = 384
BORDER_THRESHOLD = 10
MIN_FOREGROUND = 0.05
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class Geometry:
    """original (x, y) -> model input: ((x - crop_x0) + pad_left) * scale (same for y with crop_y0, pad_top).

    `fov_status` is "ok", "not_applicable_crop" or "failed:<reason>" (fallback only); the FOV
    mask itself is not stored but is reproducible from the image with src.data.fov.segment_fov.
    """

    original_width: int
    original_height: int
    crop_x0: int
    crop_y0: int
    crop_x1: int
    crop_y1: int
    pad_left: int
    pad_top: int
    side: int
    scale: float
    output_size: int
    fov_type: str = ""
    fov_status: str = ""
    fov_masked: bool = False

    def to_output(self, x: float, y: float) -> tuple[float, float]:
        return ((x - self.crop_x0 + self.pad_left) * self.scale, (y - self.crop_y0 + self.pad_top) * self.scale)

    def to_original(self, u: float, v: float) -> tuple[float, float]:
        return (u / self.scale - self.pad_left + self.crop_x0, v / self.scale - self.pad_top + self.crop_y0)

    def as_dict(self) -> dict:
        return asdict(self)


def border_box(image: np.ndarray, threshold: int = BORDER_THRESHOLD) -> tuple[int, int, int, int]:
    """LEGACY (midpoint dry runs and ORB review scores only): (x0, y0, x1, y1) of all non-black
    pixels. Superseded by FOV segmentation because burned-in overlays count as foreground."""
    h, w = image.shape[:2]
    gray = image.max(axis=2) if image.ndim == 3 else image
    gray = cv2.medianBlur(np.ascontiguousarray(gray.astype(np.uint8)), 5)
    fg = gray > threshold
    if fg.mean() < MIN_FOREGROUND:
        return 0, 0, w, h
    ys, xs = np.nonzero(fg)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _geometry(h: int, w: int, box: tuple[int, int, int, int], size: int, **fov) -> Geometry:
    x0, y0, x1, y1 = box
    cw, ch = x1 - x0, y1 - y0
    side = max(cw, ch)
    return Geometry(original_width=w, original_height=h, crop_x0=x0, crop_y0=y0, crop_x1=x1, crop_y1=y1,
                    pad_left=(side - cw) // 2, pad_top=(side - ch) // 2, side=side, scale=size / side,
                    output_size=size, **fov)


def plan_legacy_geometry(image: np.ndarray, size: int = INPUT_SIZE) -> Geometry:
    """LEGACY border-box geometry (reproduces midpoint evidence only; not used for model input)."""
    h, w = image.shape[:2]
    return _geometry(h, w, border_box(image), size, fov_type="legacy", fov_status="legacy_border_box")


def plan_fov(image: np.ndarray, fov_type: str, size: int = INPUT_SIZE,
             on_fov_failure: str = "raise") -> tuple[Geometry, np.ndarray | None]:
    """Geometry plus the full-resolution FOV mask (None when no masking is applied)."""
    if on_fov_failure not in ("raise", "fallback"):
        raise ValueError(f"on_fov_failure must be 'raise' or 'fallback', not {on_fov_failure!r}")
    h, w = image.shape[:2]
    if fov_type == "crop":
        res, mask = no_fov(image), None
    elif fov_type == "full":
        mask, res = segment_fov(image)
        if mask is None and on_fov_failure == "raise":
            raise FOVError(f"FOV segmentation {res.status} (area {res.area_fraction}, solidity {res.solidity})")
    else:
        raise ValueError(f"fov_type must be 'full' or 'crop', not {fov_type!r}")
    g = _geometry(h, w, res.box, size, fov_type=fov_type, fov_status=res.status, fov_masked=mask is not None)
    return g, mask


def plan_geometry(image: np.ndarray, fov_type: str, size: int = INPUT_SIZE, on_fov_failure: str = "raise") -> Geometry:
    return plan_fov(image, fov_type, size, on_fov_failure)[0]


def apply_geometry(array: np.ndarray, g: Geometry, is_mask: bool = False) -> np.ndarray:
    """Crop, pad to square and resize an image (H×W×3 uint8) or mask (H×W) with plan `g`."""
    if array.shape[:2] != (g.original_height, g.original_width):
        raise ValueError(f"array size {array.shape[:2]} does not match geometry "
                         f"{(g.original_height, g.original_width)}")
    crop = array[g.crop_y0:g.crop_y1, g.crop_x0:g.crop_x1]
    shape = (g.side, g.side) + crop.shape[2:]
    square = np.zeros(shape, dtype=array.dtype)
    square[g.pad_top:g.pad_top + crop.shape[0], g.pad_left:g.pad_left + crop.shape[1]] = crop
    if is_mask:
        interp = cv2.INTER_NEAREST
    else:
        interp = cv2.INTER_AREA if g.side > g.output_size else cv2.INTER_LINEAR
    return cv2.resize(square, (g.output_size, g.output_size), interpolation=interp)


def normalise(image: np.ndarray) -> np.ndarray:
    """H×W×3 uint8 -> 3×H×W float32, ImageNet-normalised."""
    x = image.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


@dataclass(frozen=True)
class AugmentParams:
    flip: bool
    angle: float
    crop_box: tuple[int, int, int, int]
    brightness: float
    contrast: float
    saturation: float


def sample_augmentation(rng: np.random.Generator, size: int = INPUT_SIZE) -> AugmentParams:
    area = rng.uniform(0.85, 1.0) * size * size
    aspect = np.exp(rng.uniform(np.log(0.9), np.log(1.1)))
    cw = int(round(min(size, np.sqrt(area * aspect))))
    ch = int(round(min(size, np.sqrt(area / aspect))))
    x0 = int(rng.integers(0, size - cw + 1))
    y0 = int(rng.integers(0, size - ch + 1))
    return AugmentParams(flip=bool(rng.random() < 0.5), angle=float(rng.uniform(-15, 15)),
                         crop_box=(x0, y0, x0 + cw, y0 + ch), brightness=float(rng.uniform(0.9, 1.1)),
                         contrast=float(rng.uniform(0.9, 1.1)), saturation=float(rng.uniform(0.9, 1.1)))


def _spatial(array: np.ndarray, p: AugmentParams, is_mask: bool) -> np.ndarray:
    size = array.shape[0]
    out = array[:, ::-1] if p.flip else array
    m = cv2.getRotationMatrix2D((size / 2, size / 2), p.angle, 1.0)
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
    out = cv2.warpAffine(np.ascontiguousarray(out), m, (size, size), flags=interp,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    x0, y0, x1, y1 = p.crop_box
    out = out[y0:y1, x0:x1]
    return cv2.resize(out, (size, size), interpolation=interp)


def _colour(image: np.ndarray, p: AugmentParams) -> np.ndarray:
    x = image.astype(np.float32)
    x = x * p.brightness
    mean = x.mean()
    x = (x - mean) * p.contrast + mean
    gray = x.mean(axis=2, keepdims=True)
    x = (x - gray) * p.saturation + gray
    return np.clip(x, 0, 255).astype(np.uint8)


def augment(image: np.ndarray, masks: dict[str, np.ndarray], p: AugmentParams):
    """Apply one sampled augmentation to an image (384×384×3 uint8) and aligned masks."""
    img = _colour(_spatial(image, p, is_mask=False), p)
    return img, {k: _spatial(v, p, is_mask=True) for k, v in masks.items()}


# Stray annotation pixels tolerated outside the field (fraction of the mask's pixels). Three Chaksu
# Bosch disc masks contain one isolated pixel at (52, 1406), on the corner marker, far from the disc;
# more than 0.1 % outside means the field would cut real anatomy and raises.
MAX_ANNOTATION_OUTSIDE_FRACTION = 0.001


def anatomy_outside_fov(masks: dict[str, np.ndarray], fov_mask: np.ndarray | None) -> dict[str, int]:
    """Annotation pixels lying outside the FOV mask (should be 0; >0 means the field cut anatomy)."""
    if fov_mask is None:
        return {k: 0 for k in masks}
    return {k: int(((v > 0) & (fov_mask == 0)).sum()) for k, v in masks.items()}


def preprocess(image: np.ndarray, masks: dict[str, np.ndarray] | None = None, *, fov_type: str,
               train: bool = False, rng: np.random.Generator | None = None, size: int = INPUT_SIZE,
               on_fov_failure: str = "raise"):
    """Full pipeline. Returns (image CHW float32, masks {name: H×W uint8}, geometry, augmentation or None).

    Raises `FOVError` for an implausible field (unless `on_fov_failure="fallback"`) and
    `ValueError` if any annotation pixel lies outside the field (anatomy would be lost).
    """
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("image must be H×W×3 uint8 RGB")
    masks = masks or {}
    for k, v in masks.items():
        if v.shape[:2] != image.shape[:2]:
            raise ValueError(f"mask {k!r} size {v.shape[:2]} does not match image {image.shape[:2]}")
    g, fov_mask = plan_fov(image, fov_type, size, on_fov_failure)
    lost = {k: n for k, n in anatomy_outside_fov(masks, fov_mask).items()
            if n > MAX_ANNOTATION_OUTSIDE_FRACTION * max(1, int((masks[k] > 0).sum()))}
    if lost:
        raise ValueError(f"annotation pixels outside the field of view: {lost}")
    src = image * fov_mask[:, :, None] if fov_mask is not None else image
    img = apply_geometry(src, g)
    out_masks = {k: apply_geometry(v, g, is_mask=True) for k, v in masks.items()}
    x, out_masks, aug = finish(img, out_masks, train=train, rng=rng, size=size)
    return x, out_masks, g, aug


def resize_stage(image: np.ndarray, masks: dict[str, np.ndarray] | None = None, *, fov_type: str,
                 size: int = INPUT_SIZE, on_fov_failure: str = "raise"):
    """Deterministic part of `preprocess` (FOV, crop, pad, resize): (uint8 image, masks, geometry).

    `finish(*resize_stage(...)[:2], ...)` equals `preprocess(...)` exactly; the preprocessing cache
    (src/data/cache.py) stores this stage so training does not re-decode full-size images.
    """
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("image must be H×W×3 uint8 RGB")
    masks = masks or {}
    for k, v in masks.items():
        if v.shape[:2] != image.shape[:2]:
            raise ValueError(f"mask {k!r} size {v.shape[:2]} does not match image {image.shape[:2]}")
    g, fov_mask = plan_fov(image, fov_type, size, on_fov_failure)
    lost = {k: n for k, n in anatomy_outside_fov(masks, fov_mask).items()
            if n > MAX_ANNOTATION_OUTSIDE_FRACTION * max(1, int((masks[k] > 0).sum()))}
    if lost:
        raise ValueError(f"annotation pixels outside the field of view: {lost}")
    src = image * fov_mask[:, :, None] if fov_mask is not None else image
    return apply_geometry(src, g), {k: apply_geometry(v, g, is_mask=True) for k, v in masks.items()}, g


def finish(img: np.ndarray, masks: dict[str, np.ndarray], *, train: bool = False,
           rng: np.random.Generator | None = None, size: int = INPUT_SIZE):
    """Stochastic/normalising part: (CHW float32 image, masks, augmentation or None)."""
    aug = None
    if train:
        if rng is None:
            raise ValueError("training augmentation requires an explicit numpy Generator")
        aug = sample_augmentation(rng, size)
        img, masks = augment(img, masks, aug)
    return normalise(img), masks, aug
