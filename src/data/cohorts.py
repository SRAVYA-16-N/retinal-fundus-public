"""Evaluation cohorts derived from the manifest (defined now; no model results exist yet).

Primary cohort: every eligible row of the evaluated split, image-weighted (each source file
counts once, including both members of an exact-duplicate pair). The official source Test
inventory is never altered.

Exact-duplicate sensitivity cohort: the primary cohort with each within-dataset
exact-duplicate group (identical file bytes or decoded pixels; `exact_duplicate` links)
reduced to one representative, the member with the smallest `node_id` among the rows in the
cohort. The choice depends only on identifiers, never on labels or predictions, and the same
cohort is used for every compared model. Results on it are reported as a sensitivity
analysis, separately from (never instead of) the primary results.

Manifest column `exact_duplicate_set`: `<dataset>_X<nnn>` for members of an exact-duplicate
group (numbered per dataset by smallest member), blank otherwise.
"""

from __future__ import annotations

import pandas as pd


def exact_duplicate_sets(nodes: list[str], links: pd.DataFrame) -> dict[str, str]:
    """node_id -> exact-duplicate set id, for nodes in a within-dataset exact-duplicate group."""
    ex = links[(links.link_type == "exact_duplicate") & (links.scope == "within")]
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    known = set(nodes)
    for r in ex.itertuples(index=False):
        if r.node_a not in known or r.node_b not in known:
            raise ValueError(f"exact-duplicate link endpoint not in manifest: {r.node_a} / {r.node_b}")
        a, b = find(r.node_a), find(r.node_b)
        if a != b:
            parent[max(a, b)] = min(a, b)
    members: dict[str, list[str]] = {}
    for n in parent:
        members.setdefault(find(n), []).append(n)
    out: dict[str, str] = {}
    counters: dict[str, int] = {}
    for root in sorted(members, key=lambda r: min(members[r])):
        ds = root.split(":", 1)[0]
        counters[ds] = counters.get(ds, 0) + 1
        for n in members[root]:
            out[n] = f"{ds}_X{counters[ds]:03d}"
    return out


def primary_cohort(manifest: pd.DataFrame, dataset: str, split: str) -> pd.DataFrame:
    rows = manifest[(manifest.dataset == dataset) & (manifest.split == split) & (manifest.binary_eligible == "true")]
    return rows.sort_values("node_id").reset_index(drop=True)


def exact_duplicate_sensitivity_cohort(manifest: pd.DataFrame, dataset: str, split: str) -> pd.DataFrame:
    """Primary cohort with one representative (smallest node_id) per exact-duplicate set."""
    rows = primary_cohort(manifest, dataset, split)
    in_set = rows[rows.exact_duplicate_set != ""]
    keep = set(in_set.groupby("exact_duplicate_set").node_id.min())
    drop = set(in_set.node_id) - keep
    return rows[~rows.node_id.isin(drop)].reset_index(drop=True)
