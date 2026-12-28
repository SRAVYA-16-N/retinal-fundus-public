"""Binary classification and calibration metrics (numpy only), as fixed by configs/protocol.yaml.

Conventions (applied everywhere):
- Positive class = label 1 (glaucoma / glaucoma suspect). `prob` = model probability of class 1
  (softmax of the two logits, or the mean of seed probabilities for an ensemble).
- Thresholded prediction: positive iff prob >= threshold.
- Undefined values are NaN and are counted, never silently replaced:
  ROC AUC / Youden J need both classes; sensitivity needs >= 1 positive; specificity >= 1 negative;
  precision needs >= 1 predicted positive; F1 needs precision and sensitivity (F1 = 0 if both are 0).
- Youden threshold (validation only): candidates are the distinct validation probabilities; the
  maximiser of J = sens + spec - 1; ties -> higher specificity, then higher threshold.
- Sensitivity at 90 % specificity has two different meanings, reported separately:
  * `sens_at_spec_descriptive`: on the evaluated cohort's own ROC step curve, the highest TPR among
    operating points with FPR <= 0.10 (no interpolation). Descriptive only - it peeks at that cohort.
  * deployable: the threshold chosen on validation (`spec_threshold`: smallest validation threshold
    with specificity >= 0.90), applied unchanged to the evaluated cohort.
- ECE: 15 equal-mass bins. Items are ordered by (prob, original position) - a stable sort, so ties
  are deterministic - and split with `np.array_split` (bin sizes differ by at most one). Empty bins
  (fewer than 15 items) are skipped. ECE = sum_b n_b/N * |mean(y_b) - mean(p_b)|.
- Brier = mean((p - y)^2). NLL = -mean(y log p + (1 - y) log(1 - p)) with p clipped to
  [1e-7, 1 - 1e-7] (only affects probabilities that round to 0 or 1 in float32).
"""

from __future__ import annotations

import math

import numpy as np

EPS = 1e-7
ECE_BINS = 15
TARGET_SPECIFICITY = 0.90


def _arrays(y, p) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("labels and probabilities must be 1-D arrays of equal length")
    if not set(np.unique(y).tolist()) <= {0, 1}:
        raise ValueError("labels must be 0/1")
    if not np.all(np.isfinite(p)) or p.min() < 0 or p.max() > 1:
        raise ValueError("probabilities must be finite and within [0, 1]")
    return y, p


def roc_auc(y, p) -> float:
    """Mann-Whitney AUC with average ranks for ties (equals sklearn roc_auc_score); NaN if one class."""
    y, p = _arrays(y, p)
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    if n1 == 0 or n0 == 0:
        return math.nan
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    sp = p[order]
    i = 0
    while i < len(sp):  # average ranks over ties
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def confusion(y, p, threshold: float) -> dict:
    y, p = _arrays(y, p)
    pred = p >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    tn = int(np.sum(~pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def _div(a: float, b: float) -> float:
    return a / b if b else math.nan


def thresholded(y, p, threshold: float) -> dict:
    c = confusion(y, p, threshold)
    sens = _div(c["tp"], c["tp"] + c["fn"])
    spec = _div(c["tn"], c["tn"] + c["fp"])
    prec = _div(c["tp"], c["tp"] + c["fp"])
    if math.isnan(sens) or math.isnan(prec):
        f1 = math.nan
    else:
        f1 = 0.0 if sens + prec == 0 else 2 * prec * sens / (prec + sens)
    acc = _div(c["tp"] + c["tn"], sum(c.values()))
    return {"threshold": float(threshold), "sensitivity": sens, "specificity": spec, "precision": prec,
            "f1": f1, "accuracy": acc, "confusion": c}


def youden_threshold(y, p) -> dict:
    """Validation-only operating threshold (see module docstring for tie handling)."""
    y, p = _arrays(y, p)
    if y.min() == y.max():
        raise ValueError("Youden threshold needs both classes in the validation cohort")
    best = None
    for t in np.unique(p):
        m = thresholded(y, p, float(t))
        key = (m["sensitivity"] + m["specificity"] - 1, m["specificity"], float(t))
        if best is None or key > best[0]:
            best = (key, m)
    (j, _, _), m = best
    return {"rule": "youden_j_max; ties -> higher specificity, then higher threshold", "threshold": m["threshold"],
            "youden_j": float(j), "sensitivity": m["sensitivity"], "specificity": m["specificity"],
            "n": int(len(y)), "positives": int(y.sum())}


def spec_threshold(y, p, target: float = TARGET_SPECIFICITY) -> dict:
    """Deployable threshold for 'sensitivity at 90 % specificity': chosen on validation."""
    y, p = _arrays(y, p)
    if y.min() == y.max():
        raise ValueError("needs both classes")
    for t in np.unique(p):  # ascending: the smallest threshold meeting the target maximises sensitivity
        m = thresholded(y, p, float(t))
        if m["specificity"] >= target:
            return {"rule": f"smallest validation threshold with specificity >= {target}", "threshold": float(t),
                    "sensitivity": m["sensitivity"], "specificity": m["specificity"]}
    t = float(np.nextafter(p.max(), 2.0))  # nothing predicted positive
    m = thresholded(y, p, t)
    return {"rule": f"no threshold reaches specificity {target}; all-negative threshold", "threshold": t,
            "sensitivity": m["sensitivity"], "specificity": m["specificity"]}


def sens_at_spec_descriptive(y, p, target: float = TARGET_SPECIFICITY) -> float:
    y, p = _arrays(y, p)
    if y.min() == y.max():
        return math.nan
    best = 0.0
    for t in np.append(np.unique(p), np.inf):
        m = thresholded(y, p, float(t))
        if 1 - m["specificity"] <= 1 - target + 1e-12:
            best = max(best, m["sensitivity"])
    return float(best)


def ece_equal_mass(y, p, bins: int = ECE_BINS) -> float:
    y, p = _arrays(y, p)
    order = np.argsort(p, kind="mergesort")
    total = 0.0
    for idx in np.array_split(order, bins):
        if len(idx):
            total += len(idx) / len(y) * abs(y[idx].mean() - p[idx].mean())
    return float(total)


def brier(y, p) -> float:
    y, p = _arrays(y, p)
    return float(np.mean((p - y) ** 2))


def nll(y, p) -> float:
    y, p = _arrays(y, p)
    q = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def all_metrics(y, p, threshold: float, spec_thr: float | None = None) -> dict:
    """Every planned metric for one cohort at a validation-chosen threshold."""
    y, p = _arrays(y, p)
    out = {"n": int(len(y)), "positives": int(y.sum()), "negatives": int(len(y) - y.sum()),
           "roc_auc": roc_auc(y, p), **thresholded(y, p, threshold),
           "sens_at_90spec_descriptive": sens_at_spec_descriptive(y, p),
           "ece_15_equal_mass": ece_equal_mass(y, p), "brier": brier(y, p), "nll": nll(y, p)}
    if spec_thr is not None:
        d = thresholded(y, p, spec_thr)
        out["deployable_90spec"] = {"threshold": spec_thr, "sensitivity": d["sensitivity"],
                                    "specificity": d["specificity"]}
    return out
