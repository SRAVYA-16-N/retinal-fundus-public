"""Uncertainty scores, misclassification detection and selective prediction for the seed ensemble.

Conventions
- p: ensemble probability (mean of the seed probabilities, protocol), t: the frozen Chaksu-validation Youden
  threshold; decision = p >= t; error = decision != label.
- Every uncertainty score is oriented so that HIGHER = MORE UNCERTAIN (the image is deferred first).
- Risk-coverage: images kept in order of increasing uncertainty; equal scores are accepted together (tie groups, as
  in src/calibration.risk_coverage); risk = error rate among the kept images; AURC = sum risk * coverage increment.
- Random deferral keeps a random subset: its expected risk equals the overall error rate at every coverage, so its
  expected AURC equals that error rate. Delta AURC = AURC - error rate (< 0 = better than random deferral).
"""

from __future__ import annotations

import numpy as np

EPS = 1e-7
SCORES = ("max_probability", "predictive_entropy", "seed_disagreement", "distance_to_threshold")


def _logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def uncertainty(name: str, p: np.ndarray, seed_probs: np.ndarray, t: float) -> np.ndarray:
    """seed_probs: (n_seeds, n_images). Higher = more uncertain."""
    p = np.asarray(p, float)
    if name == "max_probability":
        return 1.0 - np.maximum(p, 1 - p)
    if name == "predictive_entropy":
        q = np.clip(p, EPS, 1 - EPS)
        return -(q * np.log(q) + (1 - q) * np.log(1 - q))
    if name == "seed_disagreement":
        return np.asarray(seed_probs, float).std(axis=0, ddof=1)
    if name == "distance_to_threshold":
        return -np.abs(_logit(p) - _logit(np.array([t]))[0])
    raise ValueError(name)


def errors(y, p, t) -> np.ndarray:
    return ((np.asarray(p) >= t).astype(int) != np.asarray(y).astype(int)).astype(int)


def auroc(target: np.ndarray, score: np.ndarray) -> float:
    """Mann-Whitney AUROC of a real-valued score (average ranks, ties count 0.5); NaN when one class is absent."""
    from scipy.stats import rankdata

    target, score = np.asarray(target).astype(int), np.asarray(score, float)
    n1, n0 = int(target.sum()), int((target == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[target == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def risk_coverage(y, p, t, u) -> dict:
    y, p, u = np.asarray(y).astype(int), np.asarray(p, float), np.asarray(u, float)
    n = len(y)
    err = errors(y, p, t)
    order = np.argsort(u, kind="mergesort")
    uu, e = u[order], err[order]
    ends = np.r_[np.nonzero(np.diff(uu) != 0)[0], n - 1]
    coverage = (ends + 1) / n
    risk = np.cumsum(e)[ends] / (ends + 1)
    prev = np.r_[0.0, coverage[:-1]]
    aurc = float(np.sum(risk * (coverage - prev)))
    return {"n": n, "errors": int(err.sum()), "error_rate": float(err.mean()), "aurc": aurc,
            "delta_aurc_vs_random": aurc - float(err.mean()), "coverage": coverage, "risk": risk, "order": order,
            "ends": ends}


def at_coverage(y, p, t, u, target: float) -> dict:
    """Sensitivity / specificity / risk among the images kept at the first tie-group end reaching `target`."""
    rc = risk_coverage(y, p, t, u)
    k = int(np.searchsorted(rc["coverage"], target - 1e-12))
    keep = rc["order"][: rc["ends"][k] + 1]
    y, pred = np.asarray(y).astype(int)[keep], (np.asarray(p)[keep] >= t).astype(int)
    pos, neg = y == 1, y == 0
    return {"target": target, "coverage": float(rc["coverage"][k]), "risk": float(rc["risk"][k]),
            "sensitivity": float(pred[pos].mean()) if pos.any() else float("nan"),
            "specificity": float(1 - pred[neg].mean()) if neg.any() else float("nan"),
            "kept": int(len(keep)), "kept_positives": int(pos.sum())}


def score_metrics(y, p, seed_probs, t, name) -> dict:
    u = uncertainty(name, p, seed_probs, t)
    rc = risk_coverage(y, p, t, u)
    return {"misclassification_auroc": auroc(errors(y, p, t), u), "aurc": rc["aurc"],
            "delta_aurc_vs_random": rc["delta_aurc_vs_random"], "error_rate": rc["error_rate"],
            "errors": rc["errors"], "n": rc["n"],
            "at_coverage": [at_coverage(y, p, t, u, c) for c in (0.9, 0.8, 0.7)],
            "curve": {"coverage": rc["coverage"].tolist(), "risk": rc["risk"].tolist()}}


def bootstrap_ci(df, fn, B: int, seed: int) -> dict:
    """Stratified cluster bootstrap (src/stats.replicate_indices) of a scalar fn(row_index_array) -> float."""
    from src.stats import LEVEL, replicate_indices

    point = fn(np.arange(len(df)))
    reps = [fn(idx) for idx in replicate_indices(df, B, seed)]
    r = np.asarray([v for v in reps if np.isfinite(v)])
    lo, hi = (1 - LEVEL) / 2 * 100, (1 + LEVEL) / 2 * 100
    return {"estimate": float(point), "ci_low": float(np.percentile(r, lo)), "ci_high": float(np.percentile(r, hi)),
            "replicates": B, "undefined_replicates": int(len(reps) - len(r))}
