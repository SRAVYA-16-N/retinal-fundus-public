"""Optic-disc crops (local view) for full-fundus images, with an approved deployable size rule.

    python -m src.data.crops ratio --out <dir>                       # r from Chaksu-train masks
    python -m src.data.crops build --centres <centres_*.csv> --ratio <ratio.json> --localizer <best.pt> --out <dir>
        [--final --selection <frozen yaml> --runs-root <runs>]   # required when any centre is a test image
    python -m src.data.crops oracle --out <dir> --split test --final --selection <yaml> --runs-root <runs>  # diagnostic

Rule (approved 2026-10-16, reports/checkpoint2_execution_plan.md section 7):
- Disc diameter d = r x FOV side, where FOV side is the longer side of the retinal field box in native
  pixels (`Geometry.side`) and r is the median, over eligible Chaksu training images, of
  (equivalent diameter of the majority OD mask) / (FOV side). r is computed once from training masks;
  no validation/test annotation is used.
- Crop: a native-resolution square of side 2 x d centred on the localizer's predicted centre, taken from
  the FOV-masked image (same masking as the global view, so overlays outside the field stay removed);
  parts outside the image are zero-padded. The square is resized to 384 (INTER_AREA when shrinking,
  INTER_LINEAR when enlarging). `crop_info` records centre, side, box and scale for mapping back.
- Oracle: centre = majority-mask centroid, d = equivalent mask diameter (native). Written to a separate
  cache with `oracle: true`; FundusDataset refuses it for training and unless `allow_oracle=True`.
Cache files: local.npy (N,384,384,3) uint8, index.csv, crop_info.jsonl, meta.json (fingerprints of the
manifest, crop code, centres file, localizer checkpoint, rule and r). `CropCacheReader` verifies the array
hash and, when given `expected`, refuses a cache built from different inputs (stale cache).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.paths import REPO_ROOT, load_data_roots

OUT_SIZE = 384
CROP_DIAMETERS = 2.0
CODE_FILES = ("src/data/crops.py", "src/data/fov.py", "src/data/transforms.py")


class StaleCropCache(RuntimeError):
    pass


def _sha_lf(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def masked_native(image: np.ndarray, fov_type: str) -> tuple[np.ndarray, "object"]:
    """FOV-masked native image (full fundus) and its geometry at 384 (for the FOV side)."""
    from src.data.transforms import plan_fov

    g, fov_mask = plan_fov(image, fov_type, OUT_SIZE)
    return (image * fov_mask[:, :, None] if fov_mask is not None else image), g


def crop_square(image: np.ndarray, cx: float, cy: float, side: float, out: int = OUT_SIZE):
    """Zero-padded native square of `side` px centred at (cx, cy), resized to out x out."""
    import cv2

    s = max(2, int(round(side)))
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    h, w = image.shape[:2]
    canvas = np.zeros((s, s, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x0 + s), min(h, y0 + s)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = image[sy0:sy1, sx0:sx1]
    interp = cv2.INTER_AREA if s > out else cv2.INTER_LINEAR
    crop = cv2.resize(canvas, (out, out), interpolation=interp)
    inside = (sx1 - sx0) * (sy1 - sy0) / (s * s) if sx1 > sx0 and sy1 > sy0 else 0.0
    return crop, {"cx": cx, "cy": cy, "side": s, "x0": x0, "y0": y0, "scale": out / s,
                  "fraction_inside_image": round(inside, 4)}


def disc_ratio(manifest: pd.DataFrame, roots) -> dict:
    from src.data.datasets import _read_mask, _read_rgb

    rows = manifest[(manifest.dataset == "chaksu") & (manifest.binary_eligible == "true") & (manifest.split == "train")]
    ratios = []
    for r in rows.itertuples(index=False):
        img = _read_rgb(roots.resolve("chaksu", r.relative_path))
        _, g = masked_native(img, r.fov_type)
        m = _read_mask(roots.resolve("chaksu", r.od_mask), img.shape[:2])
        d = 2 * math.sqrt(float((m > 0).sum()) / math.pi)
        ratios.append(d / g.side)
    a = np.asarray(ratios)
    return {"r": float(np.median(a)), "n": int(len(a)), "p10": float(np.percentile(a, 10)),
            "p90": float(np.percentile(a, 90)), "source": "eligible Chaksu train majority OD masks",
            "rule": "disc diameter = r x FOV side (native); crop side = 2 x diameter"}


def _write_cache(out: Path, ids: list[str], crops: list[np.ndarray], infos: list[dict], meta: dict) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    if (out / "meta.json").exists():
        raise SystemExit(f"{out} already holds a crop cache; use a new directory")
    arr = np.lib.format.open_memmap(out / "local.npy", "w+", np.uint8, (len(ids), OUT_SIZE, OUT_SIZE, 3))
    for i, c in enumerate(crops):
        arr[i] = c
    arr.flush()
    del arr
    pd.DataFrame({"node_id": ids}).rename_axis("row").to_csv(out / "index.csv", lineterminator="\n")
    with open(out / "crop_info.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for inf in infos:
            f.write(json.dumps(inf) + "\n")
    meta = {**meta, "n": len(ids), "local_sha256": _sha_file(out / "local.npy"),
            "crop_info_sha256": _sha_file(out / "crop_info.jsonl"),
            "code_sha256_lf": {c: _sha_lf(REPO_ROOT / c) for c in CODE_FILES}}
    with open(out / "meta.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(meta, indent=2) + "\n")
    return meta


def build_predicted(centres_csv: list[Path], ratio: dict, localizer_pt: Path, out: Path, manifest_path: Path,
                    profile: str | None) -> dict:
    from src.data.datasets import _read_rgb, read_manifest

    m = read_manifest(manifest_path).set_index("node_id")
    c = pd.concat([pd.read_csv(p) for p in centres_csv]).drop_duplicates("node_id").sort_values("node_id")
    roots = load_data_roots(profile)
    ids, crops, infos = [], [], []
    for r in c.itertuples(index=False):
        row = m.loc[r.node_id]
        img, g = masked_native(_read_rgb(roots.resolve(row.dataset, row.relative_path)), row.fov_type)
        side = CROP_DIAMETERS * ratio["r"] * g.side
        crop, info = crop_square(img, r.x_native, r.y_native, side)
        ids.append(r.node_id)
        crops.append(crop)
        infos.append({**info, "source": "predicted", "low_confidence": bool(r.low_confidence), "peak": float(r.peak)})
    meta = {"oracle": False, "rule": ratio["rule"], "r": ratio["r"], "crop_diameters": CROP_DIAMETERS,
            "manifest_sha256_lf": _sha_lf(manifest_path), "localizer_sha256": _sha_file(localizer_pt),
            "centres_sha256": {Path(p).name: _sha_file(p) for p in centres_csv}}
    return _write_cache(out, ids, crops, infos, meta)


def build_oracle(node_ids: list[str], out: Path, manifest_path: Path, profile: str | None) -> dict:
    from src.data.datasets import _read_mask, _read_rgb, read_manifest

    m = read_manifest(manifest_path).set_index("node_id")
    roots = load_data_roots(profile)
    ids, crops, infos = [], [], []
    for n in sorted(node_ids):
        row = m.loc[n]
        if not row.od_mask:
            raise ValueError(f"{n}: no ground-truth disc mask for an oracle crop")
        img = _read_rgb(roots.resolve(row.dataset, row.relative_path))
        mask = _read_mask(roots.resolve(row.dataset, row.od_mask), img.shape[:2])
        masked, _ = masked_native(img, row.fov_type)
        ys, xs = np.nonzero(mask > 0)
        d = 2 * math.sqrt(len(xs) / math.pi)
        crop, info = crop_square(masked, float(xs.mean()), float(ys.mean()), CROP_DIAMETERS * d)
        ids.append(n)
        crops.append(crop)
        infos.append({**info, "source": "oracle_ground_truth"})
    meta = {"oracle": True, "rule": "ground-truth centre and equivalent diameter (diagnostic only)",
            "crop_diameters": CROP_DIAMETERS, "manifest_sha256_lf": _sha_lf(manifest_path)}
    return _write_cache(out, ids, crops, infos, meta)


class CropCacheReader:
    def __init__(self, cache_dir: Path | str, expected: dict | None = None, verify: bool = True):
        self.dir = Path(cache_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))
        cur = {c: _sha_lf(REPO_ROOT / c) for c in CODE_FILES}
        if self.meta["code_sha256_lf"] != cur:
            raise StaleCropCache(f"{self.dir}: crop code changed since the cache was built")
        for k, v in (expected or {}).items():
            if self.meta.get(k) != v:
                raise StaleCropCache(f"{self.dir}: {k} = {self.meta.get(k)!r}, expected {v!r}")
        if verify and _sha_file(self.dir / "local.npy") != self.meta["local_sha256"]:
            raise StaleCropCache(f"{self.dir}: local.npy changed since build")
        idx = pd.read_csv(self.dir / "index.csv", dtype={"row": int, "node_id": str})
        self.row_of = dict(zip(idx.node_id, idx.row))
        self.info = [json.loads(l) for l in (self.dir / "crop_info.jsonl").read_text(encoding="utf-8").splitlines()]
        self.local = np.load(self.dir / "local.npy", mmap_mode="r")

    def get(self, node_id: str) -> tuple[np.ndarray, dict]:
        i = self.row_of[node_id]
        return np.array(self.local[i]), dict(self.info[i])

    def __getstate__(self):
        s = self.__dict__.copy()
        s["local"] = None
        return s

    def __setstate__(self, s):
        self.__dict__.update(s)
        self.local = np.load(self.dir / "local.npy", mmap_mode="r")


def main(argv=None) -> int:
    from src.data.datasets import DEFAULT_MANIFEST, read_manifest

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("ratio")
    r.add_argument("--out", required=True)
    r.add_argument("--profile", default=None)
    b = sub.add_parser("build")
    b.add_argument("--centres", nargs="+", required=True)
    b.add_argument("--ratio", required=True)
    b.add_argument("--localizer", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--profile", default=None)
    b.add_argument("--final", action="store_true")
    b.add_argument("--selection", default=None)
    b.add_argument("--runs-root", default=None)
    o = sub.add_parser("oracle")
    o.add_argument("--out", required=True)
    o.add_argument("--split", required=True, choices=("val", "test"))
    o.add_argument("--final", action="store_true")
    o.add_argument("--selection", default=None)
    o.add_argument("--runs-root", default=None)
    o.add_argument("--profile", default=None)
    a = ap.parse_args(argv)

    def test_access(purpose: str) -> None:
        from src.predict import TestLockError, log_test_access

        if not a.final or not a.selection or not a.runs_root:
            raise TestLockError(f"{purpose} reads test images: requires --final, a frozen --selection and --runs-root")
        log_test_access(Path(a.runs_root), Path(a.selection), purpose, [Path(a.out).name])

    if a.cmd == "ratio":
        res = disc_ratio(read_manifest(), load_data_roots(a.profile))
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "disc_ratio.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=1))
    elif a.cmd == "build":
        m = read_manifest().set_index("node_id")
        ids = pd.concat([pd.read_csv(c, usecols=["node_id"]) for c in a.centres]).node_id
        if (m.loc[ids, "split"] == "test").any():
            test_access("predicted test crops")
        elif a.final:
            raise SystemExit("--final is only for test crops")
        meta = build_predicted([Path(p) for p in a.centres], json.loads(Path(a.ratio).read_text()), Path(a.localizer),
                               Path(a.out), DEFAULT_MANIFEST, a.profile)
        print(json.dumps({k: meta[k] for k in ("n", "r", "local_sha256")}, indent=1))
    else:
        if a.split == "test":
            test_access("oracle (ground-truth) test crops, diagnostic")
        m = read_manifest()
        ids = m[(m.dataset == "chaksu") & (m.binary_eligible == "true") & (m.split == a.split)].node_id.tolist()
        meta = build_oracle(ids, Path(a.out), DEFAULT_MANIFEST, a.profile)
        print(json.dumps({k: meta[k] for k in ("n", "oracle", "local_sha256")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
