"""Temperature scaling (validation only), reliability bins and risk-coverage (src/calibration.py)."""

from __future__ import annotations

import numpy as np
import pytest

from src import calibration as C
from src import metrics as M


def _overconfident(n=2000, factor=2.0, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1.5, n)
    y = (rng.random(n) < C.sigmoid(z)).astype(int)
    return y, C.sigmoid(factor * z)  # logits scaled by `factor`: the right temperature is about `factor`


def test_fit_recovers_temperature_positive_and_reproducible() -> None:
    y, p = _overconfident(factor=2.0)
    a, b = C.fit_temperature(y, p), C.fit_temperature(y, p)
    assert a == b and a["temperature"] > 0 and abs(a["temperature"] - 2.0) < 0.25
    assert a["nll_after"] <= a["nll_before"] and not a["at_bound"]
    y2, p2 = _overconfident(factor=0.5, seed=1)
    assert abs(C.fit_temperature(y2, p2)["temperature"] - 0.5) < 0.1  # underconfident -> T < 1


def test_monotone_map_preserves_auc_and_decisions() -> None:
    y, p = _overconfident(seed=2)
    t = C.fit_temperature(y, p)["temperature"]
    q = C.apply_temperature(p, t)
    assert M.roc_auc(y, q) == pytest.approx(M.roc_auc(y, p), abs=1e-12)
    thr = 0.3999
    assert np.array_equal(p >= thr, q >= C.map_threshold(thr, t))


def test_refuses_degenerate_validation_and_bad_temperature() -> None:
    with pytest.raises(ValueError, match="both classes"):
        C.fit_temperature([1, 1, 1], [0.2, 0.7, 0.9])
    with pytest.raises(ValueError, match="both classes"):
        C.fit_temperature([], [])
    with pytest.raises(ValueError, match="positive"):
        C.apply_temperature([0.5], 0.0)
    with pytest.raises(ValueError, match="non-finite"):
        C.fit_temperature([0, 1], [0.5, float("nan")])


def test_extreme_probabilities_stay_finite() -> None:
    q = C.apply_temperature(np.array([0.0, 1e-12, 0.5, 1 - 1e-12, 1.0]), 3.0)
    assert np.all(np.isfinite(q)) and np.all((q > 0) & (q < 1))


def test_ensemble_then_calibrate_and_target_labels_cannot_enter() -> None:
    rng = np.random.default_rng(3)
    y_val = rng.integers(0, 2, 300)
    seeds_val = np.clip(rng.random((5, 300)) * 0.5 + y_val * 0.4, 0.01, 0.99)
    seeds_tgt = rng.random((5, 80))
    out = C.calibrate_and_transfer(y_val, seeds_val, 0.4, {"ext": seeds_tgt})
    # order: ensemble (mean of seeds) first, then one temperature on the ensemble log-odds
    t = out["fit"]["temperature"]
    assert np.allclose(out["val"]["uncalibrated"], seeds_val.mean(0))
    assert np.allclose(out["targets"]["ext"]["calibrated"], C.apply_temperature(seeds_tgt.mean(0), t))
    assert t == C.fit_temperature(y_val, seeds_val.mean(0))["temperature"]  # fitted on validation only
    assert out["threshold_calibrated"] == pytest.approx(C.map_threshold(0.4, t))


def test_reliability_bins_equal_mass_and_tiny_cohorts() -> None:
    y, p = _overconfident(n=301, seed=4)
    b = C.reliability_bins(y, p)
    assert len(b) == 15 and sum(x["n"] for x in b) == 301 and max(x["n"] for x in b) - min(x["n"] for x in b) <= 1
    tiny = C.reliability_bins([0, 1, 1], [0.1, 0.8, 0.6])
    assert len(tiny) == 3  # empty bins skipped when n < bins
    assert M.ece_equal_mass([0, 1, 1], [0.1, 0.8, 0.6]) == pytest.approx(
        sum(x["n"] / 3 * abs(x["frac_pos"] - x["mean_prob"]) for x in tiny))


def test_risk_coverage_ties_and_aurc() -> None:
    # all equally confident: one tie group, accepted together
    r = C.risk_coverage([0, 1, 1, 0], [0.7, 0.7, 0.7, 0.7], threshold=0.5)
    assert r["tie_groups"] == 1 and r["coverage"] == [1.0] and r["aurc"] == pytest.approx(0.5)
    # hand-computed example; threshold 0.5, confidence = |logit(p)|
    y = np.array([1, 0, 1, 0])
    p = np.array([0.95, 0.10, 0.40, 0.60])  # the first two are right and most confident; the last two wrong
    r = C.risk_coverage(y, p, 0.5)
    assert r["coverage"] == [0.25, 0.5, 1.0]  # 0.40 and 0.60 tie at |logit| = 0.405
    assert r["risk"] == pytest.approx([0.0, 0.0, 0.5])
    assert r["aurc"] == pytest.approx(0.0 * 0.25 + 0.0 * 0.25 + 0.5 * 0.5)
    assert r["risk_at"][0] == {"target": 0.8, "coverage": 1.0, "risk": 0.5}
    assert r["full_coverage_risk"] == 0.5 and r["errors"] == 2
    one = C.risk_coverage([1], [0.9], 0.5)  # single-case cohort is defined
    assert one["aurc"] == 0.0
