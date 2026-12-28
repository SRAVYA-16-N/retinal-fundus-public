"""Representative and error galleries for A0 (Checkpoint 3; selection rule pre-declared in the execution plan §6).

    python scripts/make_c3_galleries.py --final --c2-runs <dir> --session-c <dir> --log-root <dir> [--out reports/checkpoint3]

Per test partition (Chaksu, PAPILA, ACRIMA, RIM-ONE-DL), A0 ensemble at the frozen Chaksu-validation threshold:
4 true positives and 4 true negatives drawn at random (seed 20261018), every false negative / false positive up to 8
each with the largest |logit(p) - logit(t)|, and 4 random cases. Never curated by appearance. Each panel: the 384 x 384
model input, the A0 seed-1 Grad-CAM (where computed: Chaksu, PAPILA, RIM-ONE-DL), OD/OC outlines where masks exist,
the ensemble probability, the seed SD (uncertainty) and the camera. Reading test images is logged first.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

SEED = 20261018
DS = {"chaksu": "Chaksu", "papila": "PAPILA", "acrima": "ACRIMA", "rimone_dl": "RIM-ONE-DL"}


def select(df: pd.DataFrame, thr: float, rng: np.random.Generator) -> pd.DataFrame:
    from src.calibration import logit

    df = df.assign(pred=(df.prob >= thr).astype(int), margin=np.abs(logit(df.prob) - logit(np.array([thr]))[0]))
    kind = np.where(df.pred == df.label, np.where(df.label == 1, "TP", "TN"), np.where(df.label == 1, "FN", "FP"))
    df = df.assign(kind=kind)
    parts = []
    for k in ("TP", "TN"):
        g = df[df.kind == k]
        parts.append(g.iloc[rng.permutation(len(g))[:4]])
    for k in ("FN", "FP"):
        parts.append(df[df.kind == k].sort_values("margin", ascending=False).head(8))
    parts.append(df.iloc[rng.permutation(len(df))[:4]].assign(kind=lambda x: x.kind + " (random)"))
    return pd.concat(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--c2-runs", required=True)
    ap.add_argument("--session-c", required=True)
    ap.add_argument("--log-root", required=True)
    ap.add_argument("--out", default=str(REPO / "reports" / "checkpoint3"))
    ap.add_argument("--profile", default=None)
    a = ap.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    import torch.nn.functional as F

    from src.data.datasets import FundusDataset, read_manifest
    from src.data.paths import load_data_roots
    from src.predict import TestLockError, log_test_access
    from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD

    if not a.final:
        raise TestLockError("galleries read test images: --final required (logged)")
    sel_f = REPO / "configs/test_access/checkpoint3_xai.yaml"
    a0 = yaml.safe_load((REPO / "configs/test_access/checkpoint2.yaml").read_text())["groups"]["A0"]
    log_test_access(Path(a.log_root), sel_f, "Checkpoint 3 error / representative galleries (A0)", a0, action="gallery")
    import make_c3_reports as R

    class Args:
        pass

    args = Args()
    args.c2_runs, args.session_c, args.out, args.bootstrap = a.c2_runs, a.session_c, a.out, 200
    st = R.Study(args)
    manifest, roots = read_manifest(), load_data_roots(a.profile)
    rng = np.random.default_rng(SEED)
    out = Path(a.out) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    mean, std = IMAGENET_MEAN[:, None, None], IMAGENET_STD[:, None, None]
    errors = {"FN": [], "FP": []}
    for d in DS:
        res, ens = st.evaluate("vmamba_t", "chaksu", d)
        thr = res["ensemble"]["threshold"]
        seeds, _, ids = st.seed_matrix(a0, [st.eval_file(r, d) for r in a0])
        sd = pd.Series(seeds.std(axis=0, ddof=1), index=ids)
        pick = select(ens[["node_id", "label", "prob", "camera"]].copy(), thr, rng)
        cams = {}
        npz = Path(a.session_c) / "xai" / "cams" / f"{a0[0]}__{d}.npz"
        if npz.exists():
            z = np.load(npz)
            cams = dict(zip(z["node_id"].tolist(), z["cam_lowres"].astype(np.float32)))
        ds = FundusDataset(manifest, split="test", datasets=[d], roots=roots, load_masks=d in ("chaksu", "rimone_dl"))
        index = {n: i for i, n in enumerate(ds.rows.node_id)}
        n = len(pick)
        cols = 6
        fig, axes = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(2.6 * cols, 2.9 * np.ceil(n / cols)))
        for ax in np.ravel(axes):
            ax.set_axis_off()
        for ax, (_, r) in zip(np.ravel(axes), pick.iterrows()):
            it = ds[index[r.node_id]]
            img = np.clip((it["image"] * std + mean).transpose(1, 2, 0), 0, 1)
            ax.imshow(img)
            if r.node_id in cams:
                c = F.interpolate(torch.as_tensor(cams[r.node_id])[None, None], size=img.shape[:2], mode="bilinear",
                                  align_corners=False)[0, 0].numpy()
                ax.imshow(c / c.max() if c.max() > 0 else c, cmap="jet", alpha=0.35)
            for k, col in (("od", "lime"), ("oc", "yellow")):
                if it.get("mask_present", {}).get(k):
                    ax.contour(it["masks"][k], levels=[0.5], colors=col, linewidths=0.7)
            ax.set_title(f"{r.kind}: p={r.prob:.2f} (sd {sd[r.node_id]:.2f})\ny={int(r.label)} {r.camera}".strip(), fontsize=6.5)
            if r.kind in ("FN", "FP"):
                errors[r.kind].append((d, r.node_id))
        fig.suptitle(f"A0 on {DS[d]} test: representative (random) TP/TN, highest-margin errors, random cases; threshold "
                     f"{thr:.3f} from Chaksu validation; Grad-CAM = A0 seed 1", fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"gallery_{d}.png", dpi=110)
        plt.close(fig)
    for k in errors:
        (Path(a.out) / f"failures_{k.lower()}.txt").write_text("\n".join(f"{d}\t{n}" for d, n in errors[k]) + "\n")
    print("galleries written", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
