"""Render sample batches exactly as the model sees them (after FOV masking, crop, resize).

    python scripts/make_sample_batches.py --out reports/sample_batches --index <private dir>/sample_index.csv

For every eligible dataset: 8 validation images (evaluation transform) and the same 8 drawn
from train with seeded augmentation; plus 4 ORIGA and 4 REFUGE2 images in audit mode, which are
marked AUDIT ONLY (labels unresolved, never used for training or evaluation). Disc (green) and
cup (blue) mask outlines are drawn when masks exist. Tiles carry only dataset/split/label/
FOV status and a running number; the number-to-node_id index is written separately (keep it
outside tracked reports). Selection: first rows by node_id order after a seeded shuffle
(seed 20261015) - label-independent.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from src.data.datasets import FundusDataset, read_manifest  # noqa: E402
from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402

TILE = 192
SEED = 20261015


def to_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip((x.transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN) * 255, 0, 255).astype(np.uint8)


def tile(item: dict, number: int, tag: str) -> np.ndarray:
    img = to_uint8(item["image"]).copy()
    for name, colour in (("od", (0, 255, 0)), ("oc", (0, 128, 255))):
        if item["mask_present"][name]:
            cnts, _ = cv2.findContours((item["masks"][name] > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cnts, -1, colour, 2)
    img = cv2.resize(img, (TILE, TILE), interpolation=cv2.INTER_AREA)
    label = "unresolved" if not item["label_known"] else ("glaucoma/suspect" if item["label"] == 1 else "normal")
    head = Image.new("RGB", (TILE, 30), "white")
    d = ImageDraw.Draw(head)
    d.text((3, 2), f"#{number} {item['dataset']} {item['split'] or '-'} {tag}", fill="black")
    d.text((3, 15), f"{label} | {item['geometry']['fov_status']}", fill="red" if tag == "AUDIT ONLY" else "black")
    return np.vstack([np.asarray(head), img])


def grid(tiles: list[np.ndarray], cols: int = 4) -> np.ndarray:
    blank = np.full_like(tiles[0], 255)
    while len(tiles) % cols:
        tiles.append(blank)
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def pick(ds: FundusDataset, n: int) -> list[int]:
    order = np.random.default_rng(SEED).permutation(len(ds))
    return sorted(order[:n].tolist())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--index", required=True, help="CSV mapping tile numbers to node_ids (keep untracked)")
    ap.add_argument("--profile", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    m = read_manifest()
    index = []
    number = 0
    for dataset in ("chaksu", "papila", "acrima", "rimone_dl"):
        val = FundusDataset(m, split="val", datasets=[dataset], profile=args.profile)
        tr = FundusDataset(m, split="train", datasets=[dataset], train=True, seed=SEED, profile=args.profile)
        tiles = []
        for ds, idxs, tag in ((val, pick(val, 8), "eval"), (tr, pick(tr, 8), "train-aug")):
            for i in idxs:
                number += 1
                item = ds[i]
                tiles.append(tile(item, number, tag))
                index.append({"tile": number, "file": f"{dataset}.png", "node_id": item["node_id"], "mode": tag})
        Image.fromarray(grid(tiles)).save(out / f"{dataset}.png")
    aud = FundusDataset(m, datasets=["origa", "refuge2"], audit=True, profile=args.profile)
    tiles = []
    for dataset in ("origa", "refuge2"):
        rows = [i for i in range(len(aud)) if aud.rows.dataset[i] == dataset]
        for i in sorted(np.random.default_rng(SEED).permutation(rows)[:4].tolist()):
            number += 1
            item = aud[i]
            tiles.append(tile(item, number, "AUDIT ONLY"))
            index.append({"tile": number, "file": "audit_only_origa_refuge2.png", "node_id": item["node_id"],
                          "mode": "audit"})
    Image.fromarray(grid(tiles)).save(out / "audit_only_origa_refuge2.png")
    Path(args.index).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(index).to_csv(args.index, index=False, lineterminator="\n")
    print(f"{number} tiles written to {out}; index {args.index}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
