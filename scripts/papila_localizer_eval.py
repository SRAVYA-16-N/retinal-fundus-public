"""PAPILA optic-disc localizer evaluation per expert (approved D4; never a merged consensus).

    python scripts/papila_localizer_eval.py --centres <centres_papila_*.csv ...> --out <dir> [--profile local]

For every image and each expert separately (src/data/papila_contours.py, native resolution):
- hit = the predicted centre's pixel (rounded native coordinates) lies inside that expert's rasterised disc;
- normalised error = distance from the predicted centre to that expert's disc centroid / the disc's equivalent
  diameter (2 * sqrt(area / pi)), the same definition as the Chaksu localizer evaluation.
The localizer was trained on Chaksu only; PAPILA is external for it. Glaucoma labels are not used. Centres for the
test partition come from a logged --final run of src.models.od_localizer.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def evaluate_centres(centres: pd.DataFrame, manifest: pd.DataFrame, roots) -> pd.DataFrame:
    from src.data import papila_contours as PC

    rows = manifest.set_index("node_id")
    out = []
    for c in centres.itertuples(index=False):
        row = rows.loc[c.node_id].copy()
        row["node_id"] = c.node_id
        h, w = int(row["height"]), int(row["width"])
        masks = PC.expert_masks(row, roots, (h, w))
        rec = {"node_id": c.node_id, "split": row["split"], "x_native": c.x_native, "y_native": c.y_native,
               "peak": c.peak, "low_confidence": bool(c.low_confidence)}
        xi, yi = int(round(c.x_native)), int(round(c.y_native))
        for e in PC.EXPERTS:
            od = masks[e]["od"].astype(bool)
            ys, xs = np.nonzero(od)
            inside = 0 <= yi < h and 0 <= xi < w and bool(od[yi, xi])
            diam = 2 * math.sqrt(len(xs) / math.pi) if len(xs) else float("nan")
            dist = math.hypot(c.x_native - xs.mean(), c.y_native - ys.mean()) if len(xs) else float("nan")
            rec.update({f"hit_{e}": inside, f"normalised_error_{e}": dist / diam if diam else float("nan"),
                        f"od_area_px_{e}": int(len(xs))})
        out.append(rec)
    return pd.DataFrame(out)


def summarise(df: pd.DataFrame) -> dict:
    s = {}
    for split, g in [("all", df), *df.groupby("split")]:
        s[split] = {"n": int(len(g)), "low_confidence": int(g.low_confidence.sum())}
        for e in ("exp1", "exp2"):
            s[split][e] = {"hit_rate": float(g[f"hit_{e}"].mean()),
                           "mean_normalised_error": float(g[f"normalised_error_{e}"].mean()),
                           "median_normalised_error": float(g[f"normalised_error_{e}"].median()),
                           "max_normalised_error": float(g[f"normalised_error_{e}"].max())}
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--centres", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile", default=None)
    a = ap.parse_args(argv)
    from src.data.datasets import read_manifest
    from src.data.paths import load_data_roots

    centres = pd.concat([pd.read_csv(p) for p in a.centres]).drop_duplicates("node_id")
    df = evaluate_centres(centres, read_manifest(), load_data_roots(a.profile))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "papila_localizer_eval.csv", index=False)
    s = summarise(df)
    (out / "papila_localizer_summary.json").write_text(json.dumps(s, indent=2) + "\n")
    print(json.dumps(s["all"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
