"""Dataset audits (read-only).

    python -m src.data.audit fov --manifest data/manifest.csv --out reports/fov_audit.csv
    python -m src.data.audit report --manifest data/manifest.csv --links data/links.csv \
        --reviews data/near_duplicate_reviews.csv --fov reports/fov_audit.csv --out reports

`fov` runs the FOV segmentation (src.data.fov) on every full-fundus image and records status,
crop box, legacy border box, area, solidity, residual (removed overlay) fraction, whether the
residual touches the field, and the number of annotation (disc/cup mask) pixels outside the
field. It stores no overlay content and no identifiers other than node_id.

`report` writes `dataset_audit_tables.md` (counts by dataset, eligibility, labels, cameras, sizes,
annotations, groups, splits, FOV) and `duplicates.csv` (exact duplicates and every reviewed
near-duplicate candidate with its current status and whether it produced a link).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.paths import load_data_roots


def cmd_fov(args: argparse.Namespace) -> int:
    from PIL import Image

    from src.data.fov import PARAMETERS, segment_fov
    from src.data.transforms import border_box

    m = pd.read_csv(args.manifest, dtype=str, keep_default_na=False)
    roots = load_data_roots(args.profile)
    full = m[m.fov_type == "full"]
    rows = []
    for i, r in enumerate(full.itertuples(index=False), 1):
        with Image.open(roots.resolve(r.dataset, r.relative_path)) as im:
            a = np.asarray(im.convert("RGB"))
        mask, res = segment_fov(a)
        lost = {}
        for name in ("od_mask", "oc_mask"):
            rel = getattr(r, name)
            if rel:
                with Image.open(roots.resolve(r.dataset, rel)) as im:
                    ann = np.asarray(im) > 0
                lost[name] = int((ann & (mask == 0)).sum()) if mask is not None else -1
        ob = border_box(a)
        rows.append(dict(node_id=r.node_id, dataset=r.dataset, camera=r.camera, source_split=r.source_split,
                         split=r.split, width=a.shape[1], height=a.shape[0], status=res.status,
                         area_fraction=res.area_fraction, solidity=res.solidity,
                         residual_fraction=res.residual_fraction, residual_touches_fov=res.residual_touches_fov,
                         x0=res.box[0], y0=res.box[1], x1=res.box[2], y1=res.box[3],
                         legacy_x0=ob[0], legacy_y0=ob[1], legacy_x1=ob[2], legacy_y1=ob[3],
                         od_pixels_outside_fov=lost.get("od_mask", ""), oc_pixels_outside_fov=lost.get("oc_mask", "")))
        if i % 200 == 0:
            print(f"{i}/{len(full)}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False, lineterminator="\n")
    Path(args.out).with_suffix(".parameters.json").write_text(json.dumps(PARAMETERS, indent=2) + "\n",
                                                              encoding="utf-8")
    print(out.groupby(["dataset", "camera", "status"]).size().to_string())
    return 0


def _md(df: pd.DataFrame) -> str:
    df = df.astype(str)
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(r) + " |\n" for r in df.itertuples(index=False))


def duplicates_table(links: pd.DataFrame, reviews: pd.DataFrame, fingerprints: pd.DataFrame | None) -> pd.DataFrame:
    from src.data.links import current_reviews

    rows = []
    for r in links[links.link_type == "exact_duplicate"].itertuples(index=False):
        rows.append(dict(node_a=r.node_a, node_b=r.node_b, scope=r.scope, kind="exact_duplicate",
                         phash_distance="", orb_inliers="", status="exact (automatic, byte/pixel identity)",
                         method="sha256", evidence=r.evidence, reviewer="", review_date="", link_type="exact_duplicate"))
    linked = {(r.node_a, r.node_b): r.link_type for r in links.itertuples(index=False)
              if r.link_type in ("near_duplicate_confirmed", "precautionary")}
    for r in current_reviews(reviews).itertuples(index=False):
        rows.append(dict(node_a=r.node_a, node_b=r.node_b, scope=r.scope, kind="near_duplicate_candidate",
                         phash_distance=r.phash_distance, orb_inliers=r.orb_inliers, status=r.status,
                         method=r.method, evidence=r.evidence, reviewer=r.reviewer, review_date=r.review_date,
                         link_type=linked.get((r.node_a, r.node_b), "")))
    return pd.DataFrame(rows)


def cmd_report(args: argparse.Namespace) -> int:
    m = pd.read_csv(args.manifest, dtype=str, keep_default_na=False)
    links = pd.read_csv(args.links, dtype=str, keep_default_na=False)
    reviews = pd.read_csv(args.reviews, dtype=str, keep_default_na=False)
    fov = pd.read_csv(args.fov, dtype=str, keep_default_na=False) if args.fov else None
    out = Path(args.out)
    dup = duplicates_table(links, reviews, None)
    dup.to_csv(out / "duplicates.csv", index=False, lineterminator="\n")

    order = ["chaksu", "papila", "acrima", "rimone_dl", "origa", "refuge2"]
    m["dataset"] = pd.Categorical(m.dataset, order, ordered=True)
    elig = m.binary_eligible == "true"
    s = []
    t = m.groupby("dataset", observed=True).agg(
        source_rows=("node_id", "size"), fov_type=("fov_type", "first"),
        eligible=("binary_eligible", lambda x: int((x == "true").sum())),
        positives_eligible=("label", lambda x: int(((x == "1") & elig[x.index]).sum())),
        negatives_eligible=("label", lambda x: int(((x == "0") & elig[x.index]).sum())),
        verified_patients=("patient_id", lambda x: int(x[x != ""].nunique())),
        groups_all=("group_id", "nunique"),
        groups_eligible=("group_id", lambda x: int(x[elig[x.index]].nunique())),
        exact_dup_sets=("exact_duplicate_set", lambda x: int(x[x != ""].nunique())),
        od_masks=("od_mask", lambda x: int((x != "").sum())),
        oc_masks=("oc_mask", lambda x: int((x != "").sum())),
        papila_contours=("od_contour_exp1", lambda x: int((x != "").sum())),
    ).reset_index()
    s.append("## Images, eligibility, identity and annotations\n\n" + _md(t))
    ex = m[~elig].assign(reason=lambda d: d.exclusion_reason.replace("", "(none)"))
    s.append("## Exclusions (metadata only; source files untouched)\n\n"
             + _md(ex.groupby(["dataset", "reason"], observed=True).size().rename("images").reset_index()))
    s.append("## Label status\n\n" + _md(m.groupby(["dataset", "label_status", "label"], observed=True).size()
                                         .rename("images").reset_index()))
    cam = m[m.camera != ""].groupby(["dataset", "camera"], observed=True)
    s.append("## Cameras (Chaksu)\n\n" + _md(cam.agg(images=("node_id", "size"),
                                                    eligible=("binary_eligible", lambda x: int((x == "true").sum())),
                                                    positives=("label", lambda x: int((x == "1").sum()))).reset_index()))
    m["size"] = m.width + "x" + m.height
    sz = m.groupby("dataset", observed=True)["size"].agg(distinct="nunique", most_common=lambda x: x.value_counts().index[0])
    s.append("## Image sizes\n\n" + _md(sz.reset_index()))
    sp = m[m.split != ""].groupby(["dataset", "split"], observed=True).agg(
        images=("node_id", "size"), groups=("group_id", "nunique"),
        positives=("label", lambda x: int((x == "1").sum())),
        negatives=("label", lambda x: int((x == "0").sum()))).reset_index()
    sp["positive_rate"] = (sp.positives / sp.images).round(3)
    s.append("## Candidate project splits (status: candidate_unapproved)\n\n" + _md(sp))
    csp = m[(m.dataset == "chaksu") & (m.split != "")].groupby(["split", "camera"], observed=True).agg(
        images=("node_id", "size"), positives=("label", lambda x: int((x == "1").sum()))).reset_index()
    s.append("### Chaksu split by camera\n\n" + _md(csp))
    lk = links.groupby(["link_type", "scope"]).size().rename("links").reset_index()
    s.append("## Dependence links\n\n" + _md(lk))
    rv = dup[dup.kind == "near_duplicate_candidate"]
    rv = rv.assign(dataset=rv.node_a.str.split(":").str[0])
    s.append("## Near-duplicate candidate reviews (pHash tier 0–2)\n\n"
             + _md(rv.groupby(["dataset", "status", "method", "link_type"]).size().rename("pairs").reset_index()))
    if fov is not None:
        f = fov.groupby(["dataset", "camera", "status"]).agg(
            images=("node_id", "size"),
            residual_removed=("residual_fraction", lambda x: int((x.astype(float) > 0).sum())),
            residual_touches_fov=("residual_touches_fov", lambda x: int((x == "True").sum())),
            od_cut=("od_pixels_outside_fov", lambda x: int((pd.to_numeric(x, errors="coerce").fillna(0) != 0).sum())),
            oc_cut=("oc_pixels_outside_fov", lambda x: int((pd.to_numeric(x, errors="coerce").fillna(0) != 0).sum())),
        ).reset_index()
        s.append("## Field-of-view segmentation (full-fundus images)\n\n" + _md(f))
    (out / "dataset_audit_tables.md").write_text("# Dataset audit tables (generated by `python -m src.data.audit report`)\n\n"
                                                + "\n".join(s), encoding="utf-8")
    print("wrote", out / "duplicates.csv", out / "dataset_audit_tables.md")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fov")
    f.add_argument("--manifest", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--profile", default=None)
    f.set_defaults(func=cmd_fov)
    r = sub.add_parser("report")
    r.add_argument("--manifest", required=True)
    r.add_argument("--links", required=True)
    r.add_argument("--reviews", required=True)
    r.add_argument("--fov", default=None)
    r.add_argument("--out", required=True)
    r.set_defaults(func=cmd_report)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
