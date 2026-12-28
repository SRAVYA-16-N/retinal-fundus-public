"""Typed dependence links and connected-component groups.

Link types (each keeps its own evidence; none implies another):

- `patient_verified`: documented patient identity (PAPILA clinical-sheet ID shared by OD and OS).
- `exact_duplicate`: identical file bytes or identical decoded RGB pixels (same size).
- `near_duplicate_confirmed`: candidate whose current schema-v2 review has status `confirmed`
  (disc-detail visual method, named reviewer, date). Provisional, uncertain, rejected and
  unreviewed candidates never produce this type.
- `precautionary`: strong source-internal evidence of the same eye/subject without
  documentation (Chaksu `P<n>_Image1/2` pairs). Not a patient identity.

Endpoints are global node IDs `<dataset_key>:<image_id>`; each pair is stored once with
`node_a < node_b`. `scope` is `within` or `cross`. `group_id` components are built from
within-dataset links only, so partitioning stays per dataset; cross-dataset links are kept
for the cross-dataset exclusion policy and never merge groups.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import pandas as pd

LINK_COLUMNS = ["node_a", "node_b", "scope", "link_type", "evidence", "source_reference", "reviewer",
                "review_date"]
LINK_TYPES = ("patient_verified", "exact_duplicate", "near_duplicate_confirmed", "precautionary")
CHAKSU_P = re.compile(r"^P(\d+)_Image([12])\.")

# Pairs inspected visually (downscaled montage, Claude, 2026-10-15); all others rely on naming + EXIF only.
CHAKSU_VISUALLY_PREVIEWED = {"P2", "P3", "P10"}
CHAKSU_EVIDENCE_DIR = r"private-evidence/chaksu_protocol_evidence"


def _pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def _scope(a: str, b: str) -> str:
    return "within" if a.split(":", 1)[0] == b.split(":", 1)[0] else "cross"


def patient_links(unified: pd.DataFrame) -> list[dict]:
    out = []
    pat = unified[unified.patient_id != ""]
    for pid, grp in pat.groupby("patient_id", sort=True):
        ids = sorted(grp.node_id)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = _pair(ids[i], ids[j])
                src = grp.patient_id_source.iloc[0]
                out.append(dict(node_a=a, node_b=b, scope=_scope(a, b), link_type="patient_verified",
                                evidence=f"shared verified patient_id {pid} ({src})",
                                source_reference="PAPILA ClinicalData patient_data_od/os.xlsx", reviewer="",
                                review_date=""))
    return out


def exact_duplicate_links(fingerprints: pd.DataFrame) -> list[dict]:
    out, seen = [], set()
    for key, label in (("file_sha256", "identical file bytes"), ("pixel_sha256", "identical decoded RGB pixels and size")):
        for digest, grp in fingerprints.groupby(key, sort=True):
            ids = sorted(grp.node_id)
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    a, b = _pair(ids[i], ids[j])
                    if (a, b) in seen:
                        continue
                    seen.add((a, b))
                    out.append(dict(node_a=a, node_b=b, scope=_scope(a, b), link_type="exact_duplicate",
                                    evidence=f"{label} ({key}={digest[:16]}…)",
                                    source_reference="dedup fingerprints (src/data/dedup.py)", reviewer="",
                                    review_date=""))
    return out


def _exif_time(path: Path) -> datetime | None:
    from PIL import Image

    with Image.open(path) as im:
        value = im.getexif().get(306)  # DateTime
    return datetime.strptime(value, "%Y:%m:%d %H:%M:%S") if value else None


def chaksu_precautionary_links(unified: pd.DataFrame, resolve) -> list[dict]:
    """Chaksu Bosch `P<n>_Image1/2` pairs; evidence records naming, EXIF gap and review level."""
    ch = unified[unified.dataset == "chaksu"]
    pairs: dict[str, dict[str, pd.Series]] = {}
    for _, r in ch.iterrows():
        m = CHAKSU_P.match(r.image_id)
        if m:
            pairs.setdefault(f"P{m.group(1)}", {})[m.group(2)] = r
    out = []
    for p in sorted(pairs, key=lambda s: int(s[1:])):
        members = pairs[p]
        if set(members) != {"1", "2"}:
            raise ValueError(f"Chaksu {p}: expected Image1 and Image2, found {sorted(members)}")
        r1, r2 = members["1"], members["2"]
        t1, t2 = (_exif_time(resolve("chaksu", r.relative_path)) for r in (r1, r2))
        gap = f"{abs((t2 - t1).total_seconds()):.0f} s" if t1 and t2 else "unavailable"
        level = ("naming + EXIF capture gap + downscaled visual preview (Claude, provisional; user confirmation pending)"
                 if p in CHAKSU_VISUALLY_PREVIEWED else "naming + EXIF capture gap only (not visually reviewed)")
        splits = f"{r1.source_split}/{r2.source_split}"
        a, b = _pair(r1.node_id, r2.node_id)
        out.append(dict(node_a=a, node_b=b, scope="within", link_type="precautionary",
                        evidence=f"Bosch {p}_Image1/{p}_Image2 name pair; EXIF DateTime gap {gap}; source splits {splits}; "
                                 f"evidence level: {level}",
                        source_reference=f"source filenames and EXIF; {CHAKSU_EVIDENCE_DIR}",
                        reviewer="Claude (provisional)" if p in CHAKSU_VISUALLY_PREVIEWED else "",
                        review_date="2026-10-15" if p in CHAKSU_VISUALLY_PREVIEWED else ""))
    return out


# ---------------------------------------------------------------------------------------------
# Near-duplicate candidate reviews (schema version 2).
#
# Status meanings:
#   candidate   generated by pHash (or another automatic screen); not reviewed. An ORB score
#               alone leaves a pair at `candidate` (automated screening is not a visual decision).
#   provisional a reviewer leaned towards "same image / repeat capture" without a confirming
#               visual method (e.g. thumbnails only). Never becomes a link.
#   confirmed   visual review of disc-detail crops taken from the full-resolution image (plus
#               the whole field) found corresponding structure
#               (vessel branching, disc outline, lesions) consistent with the same eye.
#   rejected    visual review found structural differences.
#   uncertain   visual review could not decide; stays visible in reports.
# Only `confirmed` rows produce `near_duplicate_confirmed` links. `uncertain` rows produce a
# link only when the caller passes the explicitly approved `uncertain_policy="precautionary"`.
# ---------------------------------------------------------------------------------------------

REVIEW_SCHEMA_VERSION = "2"
REVIEW_COLUMNS = ["schema_version", "review_id", "node_a", "node_b", "scope", "phash_distance", "orb_inliers",
                  "status", "method", "evidence", "reviewer", "review_date", "supersedes"]
REVIEW_STATUSES = ("candidate", "provisional", "confirmed", "rejected", "uncertain")
SCREEN_METHODS = ("none", "orb_screen")
VISUAL_METHODS = ("visual_thumbnail", "visual_disc_detail")
# Statuses that need a recorded reviewer/date, and which methods may support them.
_STATUS_METHODS = {
    "candidate": SCREEN_METHODS,
    "provisional": SCREEN_METHODS + VISUAL_METHODS,
    "confirmed": ("visual_disc_detail",),
    "rejected": ("visual_disc_detail",),
    "uncertain": VISUAL_METHODS,
}
_NODE = re.compile(r"^[a-z0-9_]+:\S+$")


def validate_reviews(reviews: pd.DataFrame) -> pd.DataFrame:
    """Check a review table against schema v2; return it with endpoints ordered. Raises on any violation."""
    missing = [c for c in REVIEW_COLUMNS if c not in reviews.columns]
    if missing:
        raise ValueError(f"review table is not schema v{REVIEW_SCHEMA_VERSION}: missing columns {missing}")
    df = reviews[REVIEW_COLUMNS].copy()
    problems = []
    for r in df.itertuples():
        tag = f"review {r.review_id or r.Index}"
        if r.schema_version != REVIEW_SCHEMA_VERSION:
            problems.append(f"{tag}: schema_version {r.schema_version!r}")
        if not (_NODE.match(r.node_a) and _NODE.match(r.node_b)) or r.node_a == r.node_b:
            problems.append(f"{tag}: endpoints must be distinct global node IDs")
        if r.status not in REVIEW_STATUSES:
            problems.append(f"{tag}: unknown status {r.status!r}")
            continue
        if r.method not in _STATUS_METHODS[r.status]:
            problems.append(f"{tag}: status {r.status!r} cannot rest on method {r.method!r}")
        if r.status != "candidate" and (not r.reviewer or not r.review_date):
            problems.append(f"{tag}: status {r.status!r} needs reviewer and review_date")
        if r.status in ("confirmed", "rejected") and "provisional" in r.reviewer.lower():
            problems.append(f"{tag}: a provisional reviewer cannot confirm or reject")
    if problems:
        raise ValueError("invalid near-duplicate reviews:\n  " + "\n  ".join(problems[:20]))
    pairs = [_pair(a, b) for a, b in zip(df.node_a, df.node_b)]
    df["node_a"], df["node_b"] = [p[0] for p in pairs], [p[1] for p in pairs]
    superseded = set(filter(None, df.supersedes))
    current = df[~df.review_id.isin(superseded)]
    dup = current.duplicated(["node_a", "node_b"], keep=False)
    if dup.any():
        raise ValueError(f"pairs with more than one current review: {current[dup].review_id.tolist()[:10]}")
    return df


def current_reviews(reviews: pd.DataFrame) -> pd.DataFrame:
    """The non-superseded record per pair (history rows stay in the file for audit)."""
    df = validate_reviews(reviews)
    return df[~df.review_id.isin(set(filter(None, df.supersedes)))].reset_index(drop=True)


def reviewed_near_duplicate_links(reviews: pd.DataFrame | None, uncertain_policy: str = "report") -> list[dict]:
    """Links from schema-v2 review records.

    Consumes only `confirmed` rows (link type `near_duplicate_confirmed`). `uncertain` rows are
    reported but create no link unless `uncertain_policy == "precautionary"`, which adds a
    `precautionary` link (dependence grouping only; never patient identity).
    """
    if uncertain_policy not in ("report", "precautionary"):
        raise ValueError(f"unknown uncertain_policy {uncertain_policy!r}")
    if reviews is None or reviews.empty:
        return []
    cur = current_reviews(reviews)
    out = []
    for r in cur[cur.status == "confirmed"].itertuples(index=False):
        out.append(dict(node_a=r.node_a, node_b=r.node_b, scope=_scope(r.node_a, r.node_b),
                        link_type="near_duplicate_confirmed",
                        evidence=f"{r.evidence} (pHash d={r.phash_distance}, ORB inliers={r.orb_inliers})",
                        source_reference=f"near-duplicate review {r.review_id} ({r.method})", reviewer=r.reviewer,
                        review_date=r.review_date))
    if uncertain_policy == "precautionary":
        for r in cur[cur.status == "uncertain"].itertuples(index=False):
            out.append(dict(node_a=r.node_a, node_b=r.node_b, scope=_scope(r.node_a, r.node_b),
                            link_type="precautionary",
                            evidence=f"unresolved near-duplicate candidate grouped as a precaution: {r.evidence}",
                            source_reference=f"near-duplicate review {r.review_id} ({r.method}); uncertain_policy",
                            reviewer=r.reviewer, review_date=r.review_date))
    return out


def build_links(*link_lists: list[dict]) -> pd.DataFrame:
    rows = [r for lst in link_lists for r in lst]
    df = pd.DataFrame(rows, columns=LINK_COLUMNS)
    if (df.node_a >= df.node_b).any():
        raise ValueError("links must satisfy node_a < node_b (no self-links)")
    if not df.link_type.isin(LINK_TYPES).all():
        raise ValueError("unknown link type")
    dup = df.duplicated(["node_a", "node_b", "link_type"])
    if dup.any():
        raise ValueError(f"repeated links: {df[dup].head().to_dict('records')}")
    return df.sort_values(["link_type", "node_a", "node_b"]).reset_index(drop=True)


def components(nodes: list[str], links: pd.DataFrame) -> dict[str, str]:
    """Deterministic connected components over within-dataset links.

    Returns node -> group_id `<dataset>_G<nnnnn>`, numbered per dataset in order of each
    component's smallest node_id.
    """
    parent = {n: n for n in nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in links[links.scope == "within"].itertuples(index=False):
        if r.node_a not in parent or r.node_b not in parent:
            raise ValueError(f"link endpoint not in manifest: {r.node_a} / {r.node_b}")
        ra, rb = find(r.node_a), find(r.node_b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    members: dict[str, list[str]] = {}
    for n in nodes:
        members.setdefault(find(n), []).append(n)
    group_of: dict[str, str] = {}
    counters: dict[str, int] = {}
    for root in sorted(members, key=lambda r: min(members[r])):
        dataset = root.split(":", 1)[0]
        counters[dataset] = counters.get(dataset, 0) + 1
        gid = f"{dataset}_G{counters[dataset]:05d}"
        for n in members[root]:
            group_of[n] = gid
    return group_of


def group_basis(group_of: dict[str, str], links: pd.DataFrame) -> dict[str, str]:
    types: dict[str, set[str]] = {}
    for r in links[links.scope == "within"].itertuples(index=False):
        types.setdefault(group_of[r.node_a], set()).add(r.link_type)
    return {g: "+".join(sorted(types[g])) if g in types else "singleton" for g in set(group_of.values())}
