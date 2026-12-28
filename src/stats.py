"""Stratified cluster bootstrap confidence intervals (configs/protocol.yaml `statistics`).

- Sampling unit: dependence cluster (`group_id`). Each replicate draws, within every composition
  stratum (all-negative, all-positive, mixed), as many clusters as the stratum holds, with
  replacement. Every drawn cluster contributes all its images with their own labels (a cluster
  drawn twice contributes its images twice).
- Paired comparisons use the same replicate draws for every model, so a difference (e.g. A3 - A0
  delta AUC) is computed on identical resampled cohorts.
- 2,000 replicates, percentile 95 % interval, fixed seed (DEFAULT_SEED). Replicates where a metric
  is undefined (NaN) are counted and excluded; the count is always reported.
- Labels: "patient-level" only for PAPILA (verified patients); elsewhere "image-level, clustered by
  dependence group". A CI on a fixed seed-ensemble reflects resampling of images only; it does not
  include training-seed variability (reported separately as mean +- SD over seeds).
- No p-values: hypothesis tests are deferred by the protocol.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pandas as pd

DEFAULT_B = 2000
DEFAULT_SEED = 20261016
LEVEL = 0.95


def sampling_unit(dataset: str) -> str:
    return "patient-level" if dataset == "papila" else "image-level, clustered by dependence group"


def cluster_strata(df: pd.DataFrame) -> dict[str, list[np.ndarray]]:
    """{stratum: [row-index arrays per cluster]} using each cluster's label composition."""
    out: dict[str, list[np.ndarray]] = {"all_negative": [], "all_positive": [], "mixed": []}
    for _, idx in df.groupby("group_id", sort=True).indices.items():
        labels = df.label.to_numpy()[idx]
        key = "all_negative" if labels.max() == 0 else "all_positive" if labels.min() == 1 else "mixed"
        out[key].append(np.asarray(idx))
    return out


def replicate_indices(df: pd.DataFrame, B: int = DEFAULT_B, seed: int = DEFAULT_SEED):
    """Yield B arrays of row indices (shared by every model in a paired comparison)."""
    strata = cluster_strata(df)
    rng = np.random.default_rng(seed)
    for _ in range(B):
        parts = []
        for clusters in strata.values():
            if clusters:
                pick = rng.integers(0, len(clusters), len(clusters))
                parts.extend(clusters[i] for i in pick)
        yield np.concatenate(parts)


def bootstrap(df: pd.DataFrame, prob_cols: list[str], metric: Callable[[np.ndarray, np.ndarray], float],
              B: int = DEFAULT_B, seed: int = DEFAULT_SEED, pairs: list[tuple[str, str]] | None = None) -> dict:
    """Point estimates and percentile CIs for `metric` per prob column and per (a - b) pair."""
    y = df.label.to_numpy().astype(int)
    probs = {c: df[c].to_numpy().astype(float) for c in prob_cols}
    pairs = pairs or []
    point = {c: metric(y, probs[c]) for c in prob_cols}
    for a, b in pairs:
        point[f"{a} - {b}"] = point[a] - point[b]
    reps: dict[str, list[float]] = {k: [] for k in point}
    undefined = {k: 0 for k in point}
    for idx in replicate_indices(df, B, seed):
        yy = y[idx]
        vals = {c: metric(yy, probs[c][idx]) for c in prob_cols}
        for a, b in pairs:
            vals[f"{a} - {b}"] = vals[a] - vals[b]
        for k, v in vals.items():
            if v is None or math.isnan(v):
                undefined[k] += 1
            else:
                reps[k].append(v)
    lo, hi = (1 - LEVEL) / 2 * 100, (1 + LEVEL) / 2 * 100
    out = {}
    for k in point:
        r = np.asarray(reps[k])
        out[k] = {"estimate": point[k], "ci_low": float(np.percentile(r, lo)) if len(r) else math.nan,
                  "ci_high": float(np.percentile(r, hi)) if len(r) else math.nan,
                  "replicates": B, "undefined_replicates": undefined[k]}
    strata = cluster_strata(df)
    out["_design"] = {"B": B, "seed": seed, "level": LEVEL, "method": "stratified cluster bootstrap, percentile",
                      "clusters": {k: len(v) for k, v in strata.items()}, "images": int(len(df))}
    return out
