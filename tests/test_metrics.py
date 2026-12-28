"""Metrics agree with scikit-learn and follow the documented conventions."""

from __future__ import annotations

import math

import numpy as np
import pytest

sk = pytest.importorskip("sklearn.metrics")

from src import metrics as M  # noqa: E402


def _data(n=300, seed=0, ties=False):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    p = np.clip(0.3 * y + rng.random(n) * 0.7, 0, 1)
    if ties:
        p = np.round(p, 1)
    return y, p


@pytest.mark.parametrize("ties", [False, True])
def test_auc_matches_sklearn(ties) -> None:
    y, p = _data(ties=ties)
    assert M.roc_auc(y, p) == pytest.approx(sk.roc_auc_score(y, p), abs=1e-12)


def test_thresholded_metrics_match_sklearn() -> None:
    y, p = _data()
    t = 0.5
    pred = (p >= t).astype(int)
    m = M.thresholded(y, p, t)
    assert m["sensitivity"] == pytest.approx(sk.recall_score(y, pred))
    assert m["specificity"] == pytest.approx(sk.recall_score(y, pred, pos_label=0))
    assert m["precision"] == pytest.approx(sk.precision_score(y, pred))
    assert m["f1"] == pytest.approx(sk.f1_score(y, pred))
    assert m["accuracy"] == pytest.approx(sk.accuracy_score(y, pred))
    tn, fp, fn, tp = sk.confusion_matrix(y, pred).ravel()
    assert m["confusion"] == {"tp": tp, "fp": fp, "tn": tn, "fn": fn}
    assert M.brier(y, p) == pytest.approx(sk.brier_score_loss(y, p))
    assert M.nll(y, p) == pytest.approx(sk.log_loss(y, np.clip(p, M.EPS, 1 - M.EPS)))


def test_youden_is_maximal_with_documented_ties() -> None:
    y, p = _data(ties=True)
    r = M.youden_threshold(y, p)
    js = [M.thresholded(y, p, t)["sensitivity"] + M.thresholded(y, p, t)["specificity"] - 1 for t in np.unique(p)]
    assert r["youden_j"] == pytest.approx(max(js))
    # Tie handling: two thresholds with equal J -> the higher specificity wins.
    y2 = np.array([0, 1, 0, 1])
    p2 = np.array([0.1, 0.2, 0.3, 0.4])  # J = 0.5 at t=0.2 (spec 0.5) and at t=0.4 (spec 1.0)
    r2 = M.youden_threshold(y2, p2)
    assert r2["youden_j"] == pytest.approx(0.5) and r2["threshold"] == pytest.approx(0.4) and r2["specificity"] == 1.0
    with pytest.raises(ValueError):
        M.youden_threshold([1, 1], [0.2, 0.3])


def test_sensitivity_at_specificity_descriptive_and_deployable() -> None:
    y, p = _data()
    fpr, tpr, _ = sk.roc_curve(y, p, drop_intermediate=False)
    assert M.sens_at_spec_descriptive(y, p) == pytest.approx(tpr[fpr <= 0.10 + 1e-12].max())
    r = M.spec_threshold(y, p)
    assert r["specificity"] >= 0.90


def test_ece_equal_mass_bins_and_undefined_cases() -> None:
    y, p = _data(n=31)
    order = np.argsort(p, kind="mergesort")
    manual = sum(len(b) / 31 * abs(y[b].mean() - p[b].mean()) for b in np.array_split(order, 15))
    assert M.ece_equal_mass(y, p) == pytest.approx(manual)
    assert M.ece_equal_mass([0, 1, 1], [0.1, 0.9, 0.8]) >= 0  # fewer items than bins: empty bins skipped
    assert math.isnan(M.roc_auc([1, 1, 1], [0.1, 0.5, 0.9]))
    m = M.thresholded([0, 0], [0.1, 0.2], 0.5)
    assert math.isnan(m["sensitivity"]) and math.isnan(m["precision"]) and m["specificity"] == 1.0
    with pytest.raises(ValueError):
        M.roc_auc([0, 2], [0.1, 0.2])
    with pytest.raises(ValueError):
        M.brier([0, 1], [0.1, float("nan")])
