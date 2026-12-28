"""Calibration maps compared by cross-validation WITHIN the validation split (reported only, never a criterion).

Methods (fitted on the training folds, applied to the held-out fold; out-of-fold predictions pooled per repeat):
- none: the ensemble probability as is;
- temperature: sigmoid(logit(p) / T) (src/calibration.fit_temperature);
- platt: sigmoid(a logit(p) + b);
- isotonic: monotone step function (sklearn IsotonicRegression, clipped);
- beta: sigmoid(a ln p - c ln(1 - p) + b) (Kull et al. 2017), fitted by logistic regression on the two log features.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-7
METHODS = ("none", "temperature", "platt", "isotonic", "beta")


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _sig(z):
    return 1 / (1 + np.exp(-z))


def fit(method: str, y: np.ndarray, p: np.ndarray):
    from scipy.optimize import minimize

    if method == "none":
        return lambda q: np.asarray(q, float)
    if method == "temperature":
        from src.calibration import fit_temperature

        T = fit_temperature(y, p)["temperature"]
        return lambda q: _sig(_logit(np.asarray(q, float)) / T)
    if method == "platt":
        z = _logit(p)

        def nll(w):
            q = np.clip(_sig(w[0] * z + w[1]), EPS, 1 - EPS)
            return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

        a, b = minimize(nll, [1.0, 0.0], method="L-BFGS-B").x
        return lambda q: _sig(a * _logit(np.asarray(q, float)) + b)
    if method == "isotonic":
        from sklearn.isotonic import IsotonicRegression

        iso = IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip").fit(p, y)
        return lambda q: iso.predict(np.asarray(q, float))
    if method == "beta":
        def feats(q):
            q = np.clip(np.asarray(q, float), EPS, 1 - EPS)
            return np.c_[np.log(q), -np.log(1 - q)]

        X = feats(p)

        def nll(w):
            q = np.clip(_sig(X @ w[:2] + w[2]), EPS, 1 - EPS)
            return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

        w = minimize(nll, [1.0, 1.0, 0.0], method="L-BFGS-B").x
        return lambda q: _sig(feats(q) @ w[:2] + w[2])
    raise ValueError(method)


def cross_validate(y, p, folds: int = 5, repeats: int = 10, seed: int = 20261024, ece_bins: int = 10) -> dict:
    from sklearn.model_selection import StratifiedKFold

    from src.metrics import brier, ece_equal_mass, nll

    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    res = {m: {"ece": [], "brier": [], "nll": []} for m in METHODS}
    for r in range(repeats):
        oof = {m: np.zeros_like(p) for m in METHODS}
        for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed + r).split(p, y):
            for m in METHODS:
                oof[m][te] = fit(m, y[tr], p[tr])(p[te])
        for m in METHODS:
            q = np.clip(oof[m], EPS, 1 - EPS)
            res[m]["ece"].append(ece_equal_mass(y, q, ece_bins))
            res[m]["brier"].append(brier(y, q))
            res[m]["nll"].append(nll(y, q))
    return {m: {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))} for k, v in d.items()}
            for m, d in res.items()} | {"_design": {"folds": folds, "repeats": repeats, "seed": seed,
                                                    "ece_bins_equal_mass": ece_bins, "n": int(len(y)),
                                                    "positives": int(y.sum())}}
