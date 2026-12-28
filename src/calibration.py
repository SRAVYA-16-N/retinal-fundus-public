"""Probability calibration and confidence analysis (approved Checkpoint 3 policy D2, 2026-10-18).

Temperature scaling, fitted on VALIDATION predictions only and never on a test split:
- Order: ensemble first, then calibrate. The ensemble probability is the mean of the seed probabilities (protocol);
  one temperature T per model ensemble acts on its log-odds: p_cal = sigmoid(logit(p_ens) / T).
- Objective: mean binary negative log-likelihood on the validation cohort; probabilities clipped to [1e-7, 1 - 1e-7]
  (as in src/metrics.py). Search: bounded scalar minimisation over log T with T in [0.05, 20] (scipy
  `minimize_scalar`, method "bounded", xatol 1e-8): deterministic. Single-class or empty validation cohorts are refused.
- Because the map is monotone for T > 0, ranking (ROC AUC) and every decision at a threshold are unchanged when the
  threshold is mapped the same way: t_cal = sigmoid(logit(t) / T). For transfer, T and t come from the training
  dataset's validation split and are applied unchanged.

Reliability: the same 15 equal-mass bins as the protocol ECE (stable sort by probability, `np.array_split`; bin sizes
differ by at most one; with n < bins the empty bins are skipped and counted).

Risk-coverage (selective prediction): confidence = |logit(p) - logit(t)|, the log-odds distance from the decision
threshold actually used, so referring the least-confident cases removes those closest to the decision boundary.
Cases are accepted in order of decreasing confidence; cases with equal confidence are accepted or referred together,
so the curve has one point per distinct confidence value. Risk = error rate (misclassification at threshold t) among
accepted cases. AURC = sum over tie groups of risk(after the group) x coverage added by the group (area under the
right-continuous step curve over coverage (0, 1]). Confidence is a model score, not a clinical guarantee.
"""

from __future__ import annotations

import math

import numpy as np

from src.metrics import ECE_BINS, EPS

T_BOUNDS = (0.05, 20.0)


def _y_p(y, p) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("y and p must be 1-D arrays of equal length")
    if not np.all(np.isfinite(p)):
        raise ValueError("non-finite probabilities")
    return y, p


def logit(p) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(q) - np.log1p(-q)


def sigmoid(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def apply_temperature(p, temperature: float) -> np.ndarray:
    if not temperature > 0:
        raise ValueError("temperature must be positive")
    return sigmoid(logit(p) / temperature)


def map_threshold(threshold: float, temperature: float) -> float:
    return float(apply_temperature(np.array([threshold]), temperature)[0])


def _nll(y: np.ndarray, p: np.ndarray) -> float:
    q = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def fit_temperature(y_val, p_val, bounds: tuple[float, float] = T_BOUNDS) -> dict:
    """Temperature minimising validation NLL of sigmoid(logit(p) / T). Validation data only."""
    from scipy.optimize import minimize_scalar

    y, p = _y_p(y_val, p_val)
    if len(y) == 0 or y.min() == y.max():
        raise ValueError("temperature fitting needs a validation cohort with both classes")
    z = logit(p)
    res = minimize_scalar(lambda lt: _nll(y, sigmoid(z / math.exp(lt))), bounds=tuple(map(math.log, bounds)),
                          method="bounded", options={"xatol": 1e-8})
    t = float(math.exp(res.x))
    return {"temperature": t, "nll_before": _nll(y, p), "nll_after": _nll(y, sigmoid(z / t)), "n": int(len(y)),
            "positives": int(y.sum()), "bounds": list(bounds),
            "at_bound": bool(abs(t - bounds[0]) < 1e-6 or abs(t - bounds[1]) < 1e-4)}


def reliability_bins(y, p, bins: int = ECE_BINS) -> list[dict]:
    """Equal-mass bins (as the ECE): mean predicted probability, observed positive fraction, count."""
    y, p = _y_p(y, p)
    order = np.argsort(p, kind="mergesort")
    out = []
    for idx in np.array_split(order, bins):
        if len(idx):
            out.append({"n": int(len(idx)), "mean_prob": float(p[idx].mean()), "frac_pos": float(y[idx].mean()),
                        "p_min": float(p[idx].min()), "p_max": float(p[idx].max())})
    return out


def risk_coverage(y, p, threshold: float) -> dict:
    """Selective-prediction curve with tie groups; AURC; risk at 80 % and 90 % coverage."""
    y, p = _y_p(y, p)
    n = len(y)
    if n == 0:
        raise ValueError("empty cohort")
    conf = np.abs(logit(p) - logit(np.array([threshold]))[0])
    err = ((p >= threshold).astype(np.int64) != y).astype(np.int64)
    order = np.argsort(-conf, kind="mergesort")
    c, e = conf[order], err[order]
    ends = np.r_[np.nonzero(np.diff(c) != 0)[0], n - 1]  # last index of each tie group
    cum_err = np.cumsum(e)
    coverage = (ends + 1) / n
    risk = cum_err[ends] / (ends + 1)
    prev = np.r_[0.0, coverage[:-1]]
    aurc = float(np.sum(risk * (coverage - prev)))

    def at(target: float) -> dict:
        k = int(np.searchsorted(coverage, target - 1e-12))
        return {"target": target, "coverage": float(coverage[k]), "risk": float(risk[k])}

    return {"n": int(n), "errors": int(err.sum()), "full_coverage_risk": float(err.mean()), "aurc": aurc,
            "coverage": coverage.tolist(), "risk": risk.tolist(), "tie_groups": int(len(ends)),
            "risk_at": [at(0.8), at(0.9)]}


def ensemble_mean(seed_probs) -> np.ndarray:
    """Protocol ensemble: mean of the seed probabilities (seeds x images)."""
    a = np.asarray(seed_probs, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] < 1:
        raise ValueError("seed_probs must be a (seeds, images) array")
    return a.mean(axis=0)


def calibrate_and_transfer(y_val, seed_probs_val, threshold: float, targets: dict) -> dict:
    """Ensemble, fit T on validation, map the frozen threshold, and calibrate other cohorts unchanged.

    `targets` maps a cohort name to its (seeds x images) probabilities. Target labels are not an input, so they
    cannot influence T or the threshold.
    """
    p_val = ensemble_mean(seed_probs_val)
    fit = fit_temperature(y_val, p_val)
    t = fit["temperature"]
    return {"fit": fit, "threshold": float(threshold), "threshold_calibrated": map_threshold(threshold, t),
            "val": {"uncalibrated": p_val, "calibrated": apply_temperature(p_val, t)},
            "targets": {k: {"uncalibrated": (e := ensemble_mean(v)), "calibrated": apply_temperature(e, t)}
                        for k, v in targets.items()}}
