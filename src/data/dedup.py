"""Duplicate and near-duplicate audit.

    python -m src.data.dedup fingerprint --manifests <dir> --out fingerprints.csv
    python -m src.data.dedup candidates --fingerprints fingerprints.csv --out <dir>

`fingerprint` reads every image listed in the per-dataset manifests (read-only) and records:
- `file_sha256`: SHA-256 of the file bytes;
- `pixel_sha256`: SHA-256 of `<width>x<height>:` + decoded RGB bytes (identical pixels with
  different encodings or metadata collide; different sizes never do);
- `phash`: 64-bit perceptual hash (imagehash.phash, 8x8 DCT on the greyscale image), hex.

`candidates` lists all pairs with pHash Hamming distance <= --max-distance (default 10, a
provisional review threshold, not a confirmation), within and across datasets, plus every
exact file/pixel duplicate, plus a deterministic sample of pairs just beyond the cutoff
(distance 11-16) for estimating missed candidates. Candidates are review items only; they
never become dependence links without a recorded visual decision.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.paths import load_data_roots

DATASET_KEYS = ("chaksu", "acrima", "origa", "papila", "refuge2", "rimone_dl")
PROVISIONAL_MAX_DISTANCE = 10


def node_id(dataset: str, image_id: str) -> str:
    return f"{dataset}:{image_id}"


def fingerprint_file(path: Path) -> dict:
    import imagehash
    from PIL import Image

    data = path.read_bytes()
    with Image.open(path) as im:
        im.load()
        rgb = im.convert("RGB")
        width, height = rgb.size
        pixel = hashlib.sha256(f"{width}x{height}:".encode() + rgb.tobytes()).hexdigest()
        ph = str(imagehash.phash(rgb, hash_size=8))
        mode = im.mode
    return {"file_sha256": hashlib.sha256(data).hexdigest(), "pixel_sha256": pixel, "phash": ph,
            "width": width, "height": height, "mode": mode, "bytes": len(data)}


def cmd_fingerprint(args: argparse.Namespace) -> int:
    roots = load_data_roots(args.profile)
    rows = []
    for dataset in args.datasets:
        manifest = pd.read_csv(Path(args.manifests) / f"{dataset}_manifest.regenerated.csv",
                               dtype=str, keep_default_na=False)
        for i, r in enumerate(manifest.itertuples(index=False), 1):
            path = roots.resolve(dataset, r.relative_path)
            rows.append({"node_id": node_id(dataset, r.image_id), "dataset": dataset,
                         "relative_path": r.relative_path, **fingerprint_file(path)})
            if i % 250 == 0:
                print(f"{dataset}: {i}/{len(manifest)}", flush=True)
        print(f"{dataset}: {len(manifest)} done", flush=True)
    out = pd.DataFrame(rows)
    if out["node_id"].duplicated().any():
        raise SystemExit(f"duplicate node_id: {out.loc[out.node_id.duplicated(), 'node_id'].tolist()[:5]}")
    out.to_csv(args.out, index=False, lineterminator="\n")
    return 0


def hamming_matrix_pairs(hashes: np.ndarray, max_distance: int) -> list[tuple[int, int, int]]:
    """All index pairs (i < j) with Hamming distance <= max_distance among uint64 hashes."""
    pairs = []
    for i in range(len(hashes) - 1):
        d = np.bitwise_count(np.bitwise_xor(hashes[i + 1:], hashes[i]))
        for k in np.nonzero(d <= max_distance)[0]:
            pairs.append((i, i + 1 + int(k), int(d[k])))
    return pairs


def cmd_candidates(args: argparse.Namespace) -> int:
    fp = pd.read_csv(args.fingerprints, dtype=str, keep_default_na=False)
    hashes = np.array([int(h, 16) for h in fp["phash"]], dtype=np.uint64)
    near = hamming_matrix_pairs(hashes, args.sample_max)
    rows = []
    for i, j, d in near:
        a, b = fp.iloc[i], fp.iloc[j]
        rows.append({
            "node_a": min(a.node_id, b.node_id), "node_b": max(a.node_id, b.node_id),
            "scope": "within" if a.dataset == b.dataset else "cross",
            "phash_distance": d,
            "file_identical": a.file_sha256 == b.file_sha256,
            "pixel_identical": a.pixel_sha256 == b.pixel_sha256,
        })
    # Exact duplicates are included regardless of pHash distance.
    seen = {(r["node_a"], r["node_b"]) for r in rows}
    by_node = fp.set_index("node_id")
    for key in ("file_sha256", "pixel_sha256"):
        for _, grp in fp.groupby(key):
            ids = sorted(grp.node_id)
            for x in range(len(ids)):
                for y in range(x + 1, len(ids)):
                    if (ids[x], ids[y]) in seen:
                        continue
                    seen.add((ids[x], ids[y]))
                    a, b = by_node.loc[ids[x]], by_node.loc[ids[y]]
                    rows.append({
                        "node_a": ids[x], "node_b": ids[y],
                        "scope": "within" if a.dataset == b.dataset else "cross",
                        "phash_distance": int(np.bitwise_count(np.uint64(int(a.phash, 16)) ^ np.uint64(int(b.phash, 16)))),
                        "file_identical": a.file_sha256 == b.file_sha256,
                        "pixel_identical": a.pixel_sha256 == b.pixel_sha256,
                    })
    pairs = pd.DataFrame(rows, columns=["node_a", "node_b", "scope", "phash_distance", "file_identical",
                                        "pixel_identical"])
    pairs = pairs.sort_values(["phash_distance", "node_a", "node_b"]).reset_index(drop=True)
    candidates = pairs[(pairs.phash_distance <= args.max_distance) | pairs.file_identical | pairs.pixel_identical]
    beyond = pairs[(pairs.phash_distance > args.max_distance) & ~pairs.file_identical & ~pairs.pixel_identical]
    sample = beyond.sample(n=min(args.sample_size, len(beyond)), random_state=args.seed) if len(beyond) else beyond
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(out / "phash_candidates.csv", index=False, lineterminator="\n")
    sample.sort_values(["phash_distance", "node_a"]).to_csv(out / "beyond_cutoff_sample.csv", index=False,
                                                             lineterminator="\n")
    beyond_counts = beyond.groupby(["scope", "phash_distance"]).size()
    summary = {
        "images": len(fp),
        "candidates": len(candidates),
        "candidates_by_scope": candidates.groupby("scope").size().to_dict(),
        "candidates_by_distance": candidates.groupby("phash_distance").size().to_dict(),
        "file_identical_pairs": int(candidates.file_identical.sum()),
        "pixel_identical_pairs": int(candidates.pixel_identical.sum()),
        "beyond_cutoff_pairs": {f"{k[0]}:{k[1]}": int(v) for k, v in beyond_counts.items()},
        "beyond_cutoff_sampled": len(sample),
        "max_distance": args.max_distance,
        "sample_range": [args.max_distance + 1, args.sample_max],
    }
    pd.Series(summary, dtype=object).to_json(out / "candidate_summary.json", indent=2)
    print(summary)
    return 0


def cmd_sheets(args: argparse.Namespace) -> int:
    """Labelled contact sheets: one row per pair (left node_a, right node_b), 6 pairs per sheet."""
    from PIL import Image, ImageDraw

    roots = load_data_roots(args.profile)
    pairs = pd.read_csv(args.pairs, dtype=str, keep_default_na=False)
    fp = pd.read_csv(args.fingerprints, dtype=str, keep_default_na=False).set_index("node_id")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    thumb, label_h, per_sheet = 300, 40, 6
    index_rows = []
    for s in range(0, len(pairs), per_sheet):
        chunk = pairs.iloc[s:s + per_sheet]
        sheet = Image.new("RGB", (2 * thumb + 30, len(chunk) * (thumb + label_h)), "white")
        draw = ImageDraw.Draw(sheet)
        for k, r in enumerate(chunk.itertuples(index=False)):
            y = k * (thumb + label_h)
            label = f"#{s + k + 1}  pHash d={r.phash_distance}  scope={r.scope}"
            for field, name in (("file_identical", "file_eq"), ("pixel_identical", "pixel_eq"),
                                ("orb_inliers", "ORB inliers"), ("decision", "decision")):
                if hasattr(r, field):
                    label += f"  {name}={getattr(r, field)}"
            draw.text((5, y + 3), label, fill="black")
            for col, node in enumerate((r.node_a, r.node_b)):
                dataset = node.split(":", 1)[0]
                with Image.open(roots.resolve(dataset, fp.at[node, "relative_path"])) as im:
                    t = im.convert("RGB")
                    t.thumbnail((thumb, thumb))
                x = col * (thumb + 30)
                sheet.paste(t, (x, y + label_h))
                draw.text((x + 2, y + 20), node[:48], fill="blue")
            index_rows.append({"pair": s + k + 1, "sheet": f"sheet_{s // per_sheet + 1:03d}.jpg",
                               "node_a": r.node_a, "node_b": r.node_b})
        sheet.save(out / f"sheet_{s // per_sheet + 1:03d}.jpg", quality=88)
    pd.DataFrame(index_rows).to_csv(out / "sheet_index.csv", index=False, lineterminator="\n")
    print(f"{len(pairs)} pairs on {(len(pairs) + per_sheet - 1) // per_sheet} sheets in {out}")
    return 0


def _review_panels(rgb: np.ndarray, fov_type: str, tile: int) -> tuple[np.ndarray, np.ndarray]:
    """(full view, optic-disc detail) tiles; full-fundus images are FOV-masked so overlays are hidden."""
    import cv2

    from src.data.fov import segment_fov

    img = rgb
    if fov_type == "full":
        mask, res = segment_fov(rgb)
        if mask is None:
            raise ValueError(f"FOV segmentation failed ({res.status}); cannot render a de-identified review panel")
        img = rgb * mask[:, :, None]
        x0, y0, x1, y1 = res.box
        img = img[y0:y1, x0:x1]
    h, w = img.shape[:2]
    s = tile / max(h, w)
    full = np.zeros((tile, tile, 3), np.uint8)
    small = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    full[:small.shape[0], :small.shape[1]] = small
    if fov_type == "full":
        # Disc = brightest smoothed green region; detail side = 1/4 of the field's longer side.
        g = cv2.GaussianBlur(img[:, :, 1], (0, 0), max(h, w) / 60)
        cy, cx = np.unravel_index(int(np.argmax(g)), g.shape)
        half = max(h, w) // 8
        y0, x0 = max(0, cy - half), max(0, cx - half)
        det = img[y0:y0 + 2 * half, x0:x0 + 2 * half]
    else:
        det = img  # crop datasets: the whole image is already the disc region
    detail = np.zeros((tile, tile, 3), np.uint8)
    d = cv2.resize(det, (tile, tile), interpolation=cv2.INTER_AREA if det.shape[0] > tile else cv2.INTER_CUBIC)
    detail[:] = d
    return full, detail


def cmd_review_sheets(args: argparse.Namespace) -> int:
    """De-identified review sheets: per pair [A full | B full | A disc detail | B disc detail]."""
    from PIL import Image, ImageDraw

    roots = load_data_roots(args.profile)
    pairs = pd.read_csv(args.pairs, dtype=str, keep_default_na=False)
    meta = pd.read_csv(args.manifest, dtype=str, keep_default_na=False).set_index("node_id")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tile, label_h, per_sheet = args.tile, 34, args.per_sheet
    index_rows = []
    for s in range(0, len(pairs), per_sheet):
        chunk = pairs.iloc[s:s + per_sheet]
        sheet = Image.new("RGB", (4 * tile + 30, len(chunk) * (tile + label_h)), "white")
        draw = ImageDraw.Draw(sheet)
        name = f"review_{s // per_sheet + 1:03d}.png"
        for k, r in enumerate(chunk.itertuples(index=False)):
            y = k * (tile + label_h)
            ma, mb = meta.loc[r.node_a], meta.loc[r.node_b]
            draw.text((5, y + 2), f"#{r.pair}  pHash d={r.phash_distance}  ORB inliers={r.orb_inliers}  "
                                  f"[{ma.camera or ma.fov_type} {ma.source_split}] vs [{mb.camera or mb.fov_type} "
                                  f"{mb.source_split}]", fill="black")
            draw.text((5, y + 17), f"A={r.node_a}   B={r.node_b}", fill="blue")
            panels = []
            for node, m in ((r.node_a, ma), (r.node_b, mb)):
                with Image.open(roots.resolve(m.dataset, m.relative_path)) as im:
                    panels.append(_review_panels(np.asarray(im.convert("RGB")), m.fov_type, tile))
            for col, arr in enumerate((panels[0][0], panels[1][0], panels[0][1], panels[1][1])):
                sheet.paste(Image.fromarray(arr), (col * tile + (30 if col >= 2 else 0), y + label_h))
            index_rows.append({"pair": r.pair, "sheet": name, "node_a": r.node_a, "node_b": r.node_b})
        sheet.save(out / name)
        print(name, flush=True)
    pd.DataFrame(index_rows).to_csv(out / "sheet_index.csv", index=False, lineterminator="\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fingerprint")
    f.add_argument("--manifests", required=True, help="directory with <key>_manifest.regenerated.csv")
    f.add_argument("--out", required=True)
    f.add_argument("--profile", default="local")
    f.add_argument("--datasets", nargs="+", default=list(DATASET_KEYS))
    f.set_defaults(func=cmd_fingerprint)
    c = sub.add_parser("candidates")
    c.add_argument("--fingerprints", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--max-distance", type=int, default=PROVISIONAL_MAX_DISTANCE)
    c.add_argument("--sample-max", type=int, default=16, help="upper distance for the beyond-cutoff sample")
    c.add_argument("--sample-size", type=int, default=60)
    c.add_argument("--seed", type=int, default=20261015)
    c.set_defaults(func=cmd_candidates)
    s = sub.add_parser("sheets", help="render labelled contact sheets for a pairs CSV")
    s.add_argument("--pairs", required=True)
    s.add_argument("--fingerprints", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--profile", default="local")
    s.set_defaults(func=cmd_sheets)
    v = sub.add_parser("review-sheets", help="de-identified full + disc-detail review sheets for a pairs CSV")
    v.add_argument("--pairs", required=True, help="CSV with pair, node_a, node_b, phash_distance, orb_inliers")
    v.add_argument("--manifest", required=True, help="unified manifest (node_id, dataset, relative_path, ...)")
    v.add_argument("--out", required=True)
    v.add_argument("--profile", default="local")
    v.add_argument("--tile", type=int, default=400)
    v.add_argument("--per-sheet", type=int, default=3)
    v.set_defaults(func=cmd_review_sheets)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
