"""Grouped, stratified project partitions.

Policy (protocol memo v4, Decision 4):
- Only `binary_eligible == "true"` rows are assigned; every other row keeps a blank `split`.
- Groups (`group_id`) are indivisible: a group's eligible rows always share one partition.
- Chaksu: project `test` = source Test (unchanged); `val` ≈ 20 % of eligible source Train,
  stratified by camera × group label composition; the rest is `train`.
- PAPILA, ACRIMA, RIM-ONE-DL: 70/15/15 targets over eligible rows, stratified by group label
  composition.
- ORIGA, REFUGE2: no partitions while their labels are unresolved.

Algorithm (one seeded allocation per dataset):
1. Shuffle the groups with `numpy.random.default_rng([seed, 0])` (the stream the former
   candidate 0 used, so earlier dry runs remain comparable).
2. Within each stratum (sorted by name), visit groups largest first; equal sizes keep the
   shuffled order (stable sort), so the seed only decides *which* of several equal-size groups
   goes where.
3. Put each group in the partition with the largest remaining image deficit
   (target share x stratum size - images already placed); ties go to the partition listed first
   (train, val, test).
Groups are never split. Because step 3 depends only on group sizes, the per-stratum counts --
and therefore every aggregate count, share and positive rate -- are the same for every seed.
An earlier version scored 1,000 seeded candidates and kept the best; all scores were identical
(midpoint review), so the search was removed. `balance_score` is still reported (sum over
partitions of |share - target| x 100 + |positive rate - overall rate| x 100, plus per-camera
|share - target| x 25 for Chaksu) as a descriptive deviation measure, not an optimisation target.
Tolerance checks are reported; misses are flagged, not forced.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TARGETS = {
    "chaksu": {"train": 0.8, "val": 0.2},  # within eligible source Train; test = source Test
    "papila": {"train": 0.70, "val": 0.15, "test": 0.15},
    "acrima": {"train": 0.70, "val": 0.15, "test": 0.15},
    "rimone_dl": {"train": 0.70, "val": 0.15, "test": 0.15},
}
DEFERRED = ("origa", "refuge2")
DEFAULT_SEED = 20261015


@dataclass
class SplitResult:
    dataset: str
    assignment: dict[str, str]  # node_id -> split
    score: float
    report: dict


def _group_table(rows: pd.DataFrame, stratify_camera: bool) -> pd.DataFrame:
    g = rows.groupby("group_id").agg(n=("node_id", "size"), pos=("label", lambda s: int((s == "1").sum())),
                                     camera=("camera", lambda s: "|".join(sorted(set(s)))))
    g["composition"] = np.where(g.pos == 0, "neg", np.where(g.pos == g.n, "pos", "mixed"))
    g["stratum"] = (g.camera + "/" + g.composition) if stratify_camera else g.composition
    return g.reset_index()


def _assign_once(groups: pd.DataFrame, targets: dict[str, float], rng: np.random.Generator) -> dict[str, str]:
    order = rng.permutation(len(groups))
    shuffled = groups.iloc[order].reset_index(drop=True)
    assignment: dict[str, str] = {}
    names = list(targets)
    for _, stratum in shuffled.groupby("stratum", sort=True):
        total = stratum.n.sum()
        filled = {k: 0 for k in names}
        # Largest groups first (stable, so shuffle order breaks ties).
        for _, g in stratum.sort_values("n", ascending=False, kind="stable").iterrows():
            deficit = {k: targets[k] * total - filled[k] for k in names}
            best = max(names, key=lambda k: (deficit[k], -names.index(k)))
            assignment[g.group_id] = best
            filled[best] += g.n
    return assignment


def _score(groups: pd.DataFrame, assignment: dict[str, str], targets: dict[str, float]) -> float:
    g = groups.assign(split=groups.group_id.map(assignment))
    total, pos_total = g.n.sum(), g.pos.sum()
    rate = pos_total / total
    score = 0.0
    for k, t in targets.items():
        part = g[g.split == k]
        n = part.n.sum()
        score += abs(n / total - t) * 100
        if n:
            score += abs(part.pos.sum() / n - rate) * 100
        if "camera" in g and g.camera.nunique() > 1:
            for cam, cg in g.groupby("camera"):
                cn = cg.n.sum()
                score += abs(cg[cg.split == k].n.sum() / cn - t) * 25
    return score


def tolerance_report(groups: pd.DataFrame, assignment: dict[str, str], targets: dict[str, float]) -> dict:
    g = groups.assign(split=groups.group_id.map(assignment))
    total, rate = g.n.sum(), g.pos.sum() / g.n.sum()
    largest = g.n.max() / total
    out = {"targets": targets, "eligible_images": int(total), "groups": int(len(g)),
           "positives": int(g.pos.sum()), "largest_group_share": round(float(largest), 4), "partitions": {}}
    for k, t in targets.items():
        part = g[g.split == k]
        n, pos = int(part.n.sum()), int(part.pos.sum())
        share = n / total
        share_tol = max(0.02, largest)
        p_rate = pos / n if n else float("nan")
        exp_pos = rate * n
        pos_groups = part[part.pos > 0]
        one_group_change = (pos_groups.pos.max() / n) if n and len(pos_groups) else 0.0
        rate_tol = max(0.03, one_group_change)
        if exp_pos <= 10:
            rate_ok = abs(pos - exp_pos) <= 1 + 1e-9
            rate_rule = "count within ±1 positive of proportional target"
        else:
            rate_ok = abs(p_rate - rate) <= rate_tol + 1e-9
            rate_rule = f"rate within ±{rate_tol:.3f}"
        out["partitions"][k] = {
            "images": n, "groups": int(len(part)), "positives": pos, "negatives": n - pos,
            "image_share": round(share, 4), "share_ok": bool(abs(share - t) <= share_tol + 1e-9),
            "share_tolerance": round(share_tol, 4), "positive_rate": round(p_rate, 4),
            "expected_positives": round(exp_pos, 1), "rate_ok": bool(rate_ok), "rate_rule": rate_rule,
        }
        if "camera" in g and (g.camera != "").any():
            out["partitions"][k]["cameras"] = {cam: {"images": int(cp.n.sum()), "positives": int(cp.pos.sum())}
                                               for cam, cp in part.groupby("camera")}
    out["all_within_tolerance"] = all(p["share_ok"] and p["rate_ok"] for p in out["partitions"].values())
    return out


def propose_split(unified: pd.DataFrame, dataset: str, seed: int = DEFAULT_SEED) -> SplitResult:
    if dataset in DEFERRED:
        raise ValueError(f"{dataset}: partitions deferred until its label mapping is approved")
    rows = unified[(unified.dataset == dataset) & (unified.binary_eligible == "true")]
    if dataset == "chaksu":
        bad = rows.groupby("group_id").source_split.nunique()
        if (bad > 1).any():
            raise ValueError(f"Chaksu eligible groups span source Train and Test: {bad[bad > 1].index.tolist()}")
        fixed = {n: "test" for n in rows[rows.source_split == "Test"].node_id}
        rows = rows[rows.source_split == "Train"]
    else:
        fixed = {}
    targets = TARGETS[dataset]
    groups = _group_table(rows, stratify_camera=(dataset == "chaksu"))
    rng = np.random.default_rng([seed, 0])
    a = _assign_once(groups, targets, rng)
    s = _score(groups, a, targets)
    report = tolerance_report(groups, a, targets)
    report.update(seed=seed, rng=f"numpy.random.default_rng([{seed}, 0])",
                  balance_score=round(s, 4), strata=groups.groupby("stratum").n.agg(["size", "sum"]).rename(
                      columns={"size": "groups", "sum": "images"}).to_dict("index"),
                  algorithm="seeded greedy whole-group assignment by per-stratum image deficit (single allocation)")
    if fixed:
        test = unified[unified.node_id.isin(list(fixed))]
        report["partitions"]["test"] = {"images": len(test), "groups": int(test.group_id.nunique()),
                                        "positives": int((test.label == "1").sum()),
                                        "negatives": int((test.label == "0").sum()),
                                        "note": "source Test, unchanged",
                                        "cameras": {cam: {"images": int(len(t)), "positives": int((t.label == "1").sum())}
                                                    for cam, t in test.groupby("camera")}}
    node_split = dict(fixed)
    group_split = a
    for r in rows.itertuples(index=False):
        node_split[r.node_id] = group_split[r.group_id]
    return SplitResult(dataset, node_split, s, report)


def check_no_group_overlap(unified: pd.DataFrame) -> list[str]:
    """Groups whose eligible, assigned rows occur in more than one partition (should be empty)."""
    assigned = unified[(unified.binary_eligible == "true") & (unified.split != "")]
    n = assigned.groupby("group_id").split.nunique()
    return sorted(n[n > 1].index)
