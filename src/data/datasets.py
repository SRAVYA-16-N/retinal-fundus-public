"""FundusDataset: manifest-driven, map-style dataset (numpy core; torch optional).

    from src.data.datasets import FundusDataset, collate
    ds = FundusDataset(split="val", datasets=["chaksu"])            # eligible rows only
    batch = collate([ds[i] for i in range(8)])                       # numpy batch
    # torch.utils.data.DataLoader(ds, batch_size=32, collate_fn=collate_torch)

Selection is explicit and reported (`ds.selection`): rows are filtered only by the arguments
(datasets, split, eligibility); nothing is dropped silently. Rules:
- Default selection is `binary_eligible == "true"` rows; such rows always have label 0/1.
- `audit=True` allows ineligible rows (e.g. ORIGA/REFUGE2 with unresolved labels, PAPILA
  suspects, excluded duplicates) for inspection only. Their label is reported as -1 with
  `label_known = False`; audit datasets refuse training augmentation.
- `train=True` (augmentation) requires every selected row to have `split == "train"`.
- Every image/mask path is resolved at construction through `configs/data.yaml` (profile
  argument, else DATA_PROFILE, else "local"); a missing or ambiguous file raises before any
  iteration. Source files are opened read-only and never written.

Item (dict): node_id, dataset, image_id, split, group_id, camera, fov_type, label (int64),
label_known (bool), image (3x384x384 float32, ImageNet-normalised), masks {"od","oc": 384x384
uint8 0/255} for every name in `MASK_NAMES` (zeros when absent), mask_present {name: bool},
geometry (dict, see transforms.Geometry), augmentation (dict or None).
With `local_cache` (src.data.crops.CropCacheReader) items also carry `local` (3x384x384 float32, the
optic-disc view) and `local_info` (crop provenance). Full-fundus rows take their crop from the cache;
crop-domain rows (fov_type == "crop") use the image itself as the local view (protocol rule: same
crop to both views). The local view receives the same augmentation parameters as the global view.
Oracle (ground-truth) crop caches are refused unless `allow_oracle=True` (evaluation diagnostics only).
PAPILA expert contours are not rasterised (no approved merge/rasterisation policy).
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.paths import REPO_ROOT, DataRoots, load_data_roots
from src.data.transforms import INPUT_SIZE, augment, finish, normalise, resize_stage

DEFAULT_MANIFEST = REPO_ROOT / "data" / "manifest.csv"
MASK_NAMES = ("od", "oc")
SPLITS = ("train", "val", "test")


class ManifestError(ValueError):
    """The manifest selection is inconsistent with the requested use."""


def read_manifest(path: Path | str = DEFAULT_MANIFEST) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _read_rgb(path: Path) -> np.ndarray:
    from PIL import Image

    with open(path, "rb") as f, Image.open(f) as im:
        return np.asarray(im.convert("RGB"))


def _read_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    from PIL import Image

    with open(path, "rb") as f, Image.open(f) as im:
        m = np.asarray(im)
    if m.ndim == 3:
        raise ManifestError(f"mask {path} has {m.shape[2]} channels; expected a single-channel binary mask")
    if m.shape != shape:
        raise ManifestError(f"mask {path} size {m.shape} does not match image {shape}")
    values = set(np.unique(m).tolist())
    if not values <= {0, 255}:
        raise ManifestError(f"mask {path} is not binary 0/255 (values {sorted(values)[:8]})")
    return m.astype(np.uint8)


class FundusDataset:
    def __init__(self, manifest: Path | str | pd.DataFrame = DEFAULT_MANIFEST, *, split: str | None = None,
                 datasets: list[str] | None = None, audit: bool = False, train: bool = False,
                 seed: int | None = None, profile: str | None = None, roots: DataRoots | None = None,
                 load_masks: bool = True, size: int = INPUT_SIZE, on_fov_failure: str = "raise",
                 cache=None, local_cache=None, allow_oracle: bool = False, local_view: bool | None = None) -> None:
        df = manifest if isinstance(manifest, pd.DataFrame) else read_manifest(manifest)
        n_total = len(df)
        if split is not None and split not in SPLITS:
            raise ManifestError(f"split must be one of {SPLITS}, not {split!r}")
        if train and audit:
            raise ManifestError("audit datasets cannot use training augmentation")
        if train and split != "train":
            raise ManifestError("training augmentation is only allowed with split='train'")
        if df.node_id.duplicated().any():
            raise ManifestError("manifest has duplicate node_id values")
        steps = {"manifest_rows": n_total}
        if datasets is not None:
            unknown = set(datasets) - set(df.dataset)
            if unknown:
                raise ManifestError(f"unknown datasets {sorted(unknown)}")
            df = df[df.dataset.isin(datasets)]
        steps["after_dataset_filter"] = len(df)
        if not audit:
            df = df[df.binary_eligible == "true"]
        steps["after_eligibility_filter"] = len(df)
        if split is not None:
            df = df[df.split == split]
        steps["after_split_filter"] = len(df)
        if not audit:
            bad = df[~df.label.isin(["0", "1"])]
            if len(bad):
                raise ManifestError(f"eligible rows without a binary label: {bad.node_id.tolist()[:5]}")
        if len(df) == 0:
            raise ManifestError(f"selection is empty: {steps}")
        self.rows = df.reset_index(drop=True)
        self.selection = {**steps, "selected": len(self.rows), "datasets": datasets, "split": split, "audit": audit,
                          "by_dataset": self.rows.dataset.value_counts().sort_index().to_dict()}
        self.train, self.audit, self.size, self.load_masks = train, audit, size, load_masks
        self.on_fov_failure = on_fov_failure
        # Optional src.data.cache.CacheReader: exact cached resize stage (fingerprint-checked at open).
        self.cache = cache
        self.local_cache = local_cache
        # local_view: produce item["local"]. Crop-domain rows use the image itself (no cache needed);
        # full-fundus rows need a crop cache. Default: on when a crop cache is given.
        self.local_view = (local_cache is not None) if local_view is None else bool(local_view)
        if self.local_view and local_cache is None and (self.rows.fov_type == "full").any():
            raise ManifestError("full-fundus rows need a crop cache for the local view")
        if local_cache is not None:
            if local_cache.meta.get("oracle") and not allow_oracle:
                raise ManifestError("oracle (ground-truth) crop cache refused: evaluation diagnostics only")
            if train and local_cache.meta.get("oracle"):
                raise ManifestError("oracle crops can never be used for training")
            need = self.rows[self.rows.fov_type == "full"].node_id
            missing = [n for n in need if n not in local_cache.row_of]
            if missing:
                raise ManifestError(f"{len(missing)} full-fundus rows have no local crop, e.g. {missing[:3]}")
        if cache is not None:
            if cache.meta["input_size"] != size:
                raise ManifestError(f"cache input size {cache.meta['input_size']} != {size}")
            missing = [n for n in self.rows.node_id if n not in cache.row_of]
            if missing:
                raise ManifestError(f"{len(missing)} selected rows are not in the cache, e.g. {missing[:3]}")
        if train and seed is None:
            raise ManifestError("training augmentation needs an explicit seed")
        self.seed = seed
        self.roots = roots or load_data_roots(profile)
        # Resolve every path up front (fails on missing/ambiguous files before iteration).
        self.paths = [self.roots.resolve(r.dataset, r.relative_path) for r in self.rows.itertuples()]
        self.mask_paths = [
            {name: self.roots.resolve(r.dataset, getattr(r, f"{name}_mask"))
             for name in MASK_NAMES if load_masks and getattr(r, f"{name}_mask")}
            for r in self.rows.itertuples()
        ]
        self._epoch = 0

    def __len__(self) -> int:
        return len(self.rows)

    def set_epoch(self, epoch: int) -> None:
        """Augmentation stream per (seed, epoch, index): reproducible and worker-order independent."""
        self._epoch = int(epoch)

    def __getitem__(self, index: int) -> dict:
        if not 0 <= index < len(self.rows):
            raise IndexError(index)
        r = self.rows.iloc[index]
        rng = np.random.default_rng([self.seed, self._epoch, index]) if self.train else None
        if self.cache is not None:
            img, masks, geometry_dict = self.cache.get(r.node_id)
            if not self.load_masks:
                masks = {}
        else:
            image = _read_rgb(self.paths[index])
            masks = {k: _read_mask(p, image.shape[:2]) for k, p in self.mask_paths[index].items()}
            img, masks, geometry = resize_stage(image, masks, fov_type=r.fov_type, size=self.size,
                                                on_fov_failure=self.on_fov_failure)
            geometry_dict = geometry.as_dict()
        x, out_masks, aug = finish(img, masks, train=self.train, rng=rng, size=self.size)
        known = r.label in ("0", "1")
        return {
            "node_id": r.node_id, "dataset": r.dataset, "image_id": r.image_id, "split": r.split,
            "group_id": r.group_id, "camera": r.camera, "fov_type": r.fov_type,
            "label": np.int64(int(r.label) if known else -1), "label_known": known,
            "image": x,
            "masks": {k: out_masks.get(k, np.zeros((self.size, self.size), np.uint8)) for k in MASK_NAMES},
            "mask_present": {k: k in out_masks for k in MASK_NAMES},
            "geometry": geometry_dict,
            "augmentation": asdict(aug) if aug is not None else None,
            **self._local(r, img, aug),
        }

    def _local(self, r, img, aug) -> dict:
        if not self.local_view:
            return {}
        if r.fov_type == "crop":
            raw, info = img, {"source": "image_itself (crop-domain dataset)"}
        else:
            raw, info = self.local_cache.get(r.node_id)
        if aug is not None:
            raw, _ = augment(raw, {}, aug)
        return {"local": normalise(raw), "local_info": info}


_LIST_FIELDS = ("node_id", "dataset", "image_id", "split", "group_id", "camera", "fov_type", "geometry",
                "augmentation")


def collate(items: list[dict]) -> dict:
    """Stack a list of items into a numpy batch; optional masks always have a fixed layout."""
    if not items:
        raise ValueError("empty batch")
    batch = {k: [it[k] for it in items] for k in _LIST_FIELDS}
    batch["image"] = np.stack([it["image"] for it in items])
    batch["label"] = np.array([it["label"] for it in items], dtype=np.int64)
    batch["label_known"] = np.array([it["label_known"] for it in items], dtype=bool)
    batch["masks"] = {k: np.stack([it["masks"][k] for it in items]) for k in MASK_NAMES}
    batch["mask_present"] = {k: np.array([it["mask_present"][k] for it in items], dtype=bool) for k in MASK_NAMES}
    has_local = ["local" in it for it in items]
    if any(has_local):
        if not all(has_local):
            raise ValueError("batch mixes items with and without a local view")
        batch["local"] = np.stack([it["local"] for it in items])
        batch["local_info"] = [it["local_info"] for it in items]
    return batch


def collate_torch(items: list[dict]) -> dict:
    """`collate` with array fields converted to torch tensors (requires torch)."""
    import torch

    b = collate(items)
    b["image"] = torch.from_numpy(b["image"])
    b["label"] = torch.from_numpy(b["label"])
    b["label_known"] = torch.from_numpy(b["label_known"])
    b["masks"] = {k: torch.from_numpy(v) for k, v in b["masks"].items()}
    b["mask_present"] = {k: torch.from_numpy(v) for k, v in b["mask_present"].items()}
    if "local" in b:
        b["local"] = torch.from_numpy(b["local"])
    return b
