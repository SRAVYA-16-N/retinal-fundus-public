"""Exact preprocessing cache: the deterministic 384x384 stage of every selected image.

    python -m src.data.cache build --out <dir> [--profile kaggle] [--workers 4]
    python -m src.data.cache verify --cache <dir>

Stores, per node, the output of `transforms.resize_stage` (FOV mask, crop, pad, resize; uint8 RGB)
and the resized disc/cup masks. Training/evaluation then apply only `transforms.finish`
(seeded augmentation + normalisation), so cached and uncached tensors are byte-identical
(tests/test_cache.py). Original images are only read.

Files: images.npy (N,S,S,3) uint8, od.npy / oc.npy (N,S,S) uint8, present.npy (N,2) bool,
index.csv (row, node_id), geometry.jsonl, meta.json.
meta.json fingerprints the inputs: LF SHA-256 of data/manifest.csv and of the preprocessing code
(fov.py, transforms.py, datasets.py, cache.py), the input size and the node list. `CacheReader`
refuses a cache whose fingerprint differs from the current repository (stale cache) and verifies
the array files' SHA-256 recorded at build time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.paths import REPO_ROOT, load_data_roots

CACHE_VERSION = 1
CODE_FILES = ("src/data/fov.py", "src/data/transforms.py", "src/data/datasets.py", "src/data/cache.py")
ARRAYS = ("images.npy", "od.npy", "oc.npy", "present.npy")


class StaleCacheError(RuntimeError):
    pass


def _sha_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(manifest_path: Path, size: int) -> dict:
    return {"cache_version": CACHE_VERSION, "input_size": size,
            "manifest_sha256_lf": _sha_lf(manifest_path),
            "code_sha256_lf": {c: _sha_lf(REPO_ROOT / c) for c in CODE_FILES}}


def _work(args):
    from src.data.datasets import _read_mask, _read_rgb
    from src.data.transforms import resize_stage

    path, mask_paths, fov_type, size = args
    image = _read_rgb(Path(path))
    masks = {k: _read_mask(Path(p), image.shape[:2]) for k, p in mask_paths.items()}
    img, out_masks, g = resize_stage(image, masks, fov_type=fov_type, size=size)
    return img, out_masks, g.as_dict()


def build(out: Path, manifest_path: Path, profile: str | None, workers: int, size: int = 384,
          include_audit: bool = False, datasets: list[str] | None = None) -> dict:
    from src.data.datasets import read_manifest

    m = read_manifest(manifest_path)
    sel = m[(m.binary_eligible == "true") | (include_audit & m.dataset.isin(["origa", "refuge2"]))]
    if datasets:
        sel = sel[sel.dataset.isin(datasets)]
    sel = sel.sort_values("node_id").reset_index(drop=True)
    roots = load_data_roots(profile)
    jobs = []
    for r in sel.itertuples(index=False):
        mp = {k: str(roots.resolve(r.dataset, getattr(r, f"{k}_mask"))) for k in ("od", "oc") if getattr(r, f"{k}_mask")}
        jobs.append((str(roots.resolve(r.dataset, r.relative_path)), mp, r.fov_type, size))
    out.mkdir(parents=True, exist_ok=True)
    if (out / "meta.json").exists():
        raise SystemExit(f"{out} already contains a cache; use a new directory")
    n = len(jobs)
    images = np.lib.format.open_memmap(out / "images.npy", "w+", np.uint8, (n, size, size, 3))
    od = np.lib.format.open_memmap(out / "od.npy", "w+", np.uint8, (n, size, size))
    oc = np.lib.format.open_memmap(out / "oc.npy", "w+", np.uint8, (n, size, size))
    present = np.zeros((n, 2), bool)
    geoms = []
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    results = pool.map(_work, jobs, chunksize=8) if pool else map(_work, jobs)
    for i, (img, masks, g) in enumerate(results):
        images[i] = img
        if "od" in masks:
            od[i], present[i, 0] = masks["od"], True
        if "oc" in masks:
            oc[i], present[i, 1] = masks["oc"], True
        geoms.append(g)
        if (i + 1) % 250 == 0:
            print(f"{i + 1}/{n}", flush=True)
    if pool:
        pool.shutdown()
    images.flush(), od.flush(), oc.flush()
    del images, od, oc
    np.save(out / "present.npy", present)
    sel[["node_id"]].rename_axis("row").to_csv(out / "index.csv", lineterminator="\n")
    with open(out / "geometry.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for g in geoms:
            f.write(json.dumps(g) + "\n")
    meta = {**fingerprint(manifest_path, size), "n": n, "datasets": datasets or "all eligible",
            "node_ids_sha256": hashlib.sha256("\n".join(sel.node_id).encode()).hexdigest(),
            "arrays_sha256": {a: _sha_file(out / a) for a in ARRAYS},
            "geometry_sha256": _sha_file(out / "geometry.jsonl")}
    with open(out / "meta.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(meta, indent=2) + "\n")
    return meta


class CacheReader:
    """Read-only view of a cache; refuses stale or corrupted caches."""

    def __init__(self, cache_dir: Path | str, manifest_path: Path, size: int = 384, verify_arrays: bool = True):
        self.dir = Path(cache_dir)
        meta = json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))
        current = fingerprint(manifest_path, size)
        stale = {k: (meta.get(k), v) for k, v in current.items() if meta.get(k) != v}
        if stale:
            raise StaleCacheError(f"cache {self.dir} does not match the current manifest/code: {stale}")
        if verify_arrays:
            bad = [a for a in ARRAYS if _sha_file(self.dir / a) != meta["arrays_sha256"][a]]
            if bad or _sha_file(self.dir / "geometry.jsonl") != meta["geometry_sha256"]:
                raise StaleCacheError(f"cache {self.dir} files changed since build: {bad or ['geometry.jsonl']}")
        self.meta = meta
        idx = pd.read_csv(self.dir / "index.csv", dtype={"row": int, "node_id": str})
        self.row_of = dict(zip(idx.node_id, idx.row))
        self.images = np.load(self.dir / "images.npy", mmap_mode="r")
        self.od = np.load(self.dir / "od.npy", mmap_mode="r")
        self.oc = np.load(self.dir / "oc.npy", mmap_mode="r")
        self.present = np.load(self.dir / "present.npy")
        self.geometry = [json.loads(l) for l in (self.dir / "geometry.jsonl").read_text(encoding="utf-8").splitlines()]

    def get(self, node_id: str) -> tuple[np.ndarray, dict, dict]:
        i = self.row_of.get(node_id)
        if i is None:
            raise KeyError(f"{node_id} is not in cache {self.dir}")
        masks = {}
        if self.present[i, 0]:
            masks["od"] = np.array(self.od[i])
        if self.present[i, 1]:
            masks["oc"] = np.array(self.oc[i])
        return np.array(self.images[i]), masks, self.geometry[i]

    def __getstate__(self):  # memmaps re-open in DataLoader workers
        state = self.__dict__.copy()
        for k in ("images", "od", "oc"):
            state[k] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.images = np.load(self.dir / "images.npy", mmap_mode="r")
        self.od = np.load(self.dir / "od.npy", mmap_mode="r")
        self.oc = np.load(self.dir / "oc.npy", mmap_mode="r")


def main(argv: list[str] | None = None) -> int:
    from src.data.datasets import DEFAULT_MANIFEST

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--profile", default=None)
    b.add_argument("--workers", type=int, default=4)
    b.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    b.add_argument("--size", type=int, default=384, help="384 classifier input; 512 localizer input")
    b.add_argument("--datasets", nargs="+", default=None)
    v = sub.add_parser("verify")
    v.add_argument("--size", type=int, default=384)
    v.add_argument("--cache", required=True)
    v.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    a = ap.parse_args(argv)
    if a.cmd == "build":
        meta = build(Path(a.out), Path(a.manifest), a.profile, a.workers, size=a.size, datasets=a.datasets)
        print(json.dumps({k: meta[k] for k in ("n", "manifest_sha256_lf", "arrays_sha256")}, indent=1))
    else:
        r = CacheReader(a.cache, Path(a.manifest), size=a.size)
        print(f"cache OK: {r.meta['n']} nodes, fingerprint current")
    return 0


if __name__ == "__main__":
    sys.exit(main())
