"""Gallery case selection rule (pre-declared; independent of image appearance)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import make_c3_galleries as GAL  # noqa: E402


def test_selection_rule_counts_order_and_determinism() -> None:
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({"node_id": [f"n{i}" for i in range(n)], "label": rng.integers(0, 2, n),
                       "prob": rng.random(n), "camera": ""})
    a = GAL.select(df, 0.5, np.random.default_rng(GAL.SEED))
    b = GAL.select(df, 0.5, np.random.default_rng(GAL.SEED))
    assert a.equals(b)  # reproducible
    counts = a.kind.value_counts()
    assert counts["TP"] == 4 and counts["TN"] == 4 and counts["FN"] == 8 and counts["FP"] == 8
    assert counts.filter(like="(random)").sum() == 4
    fn = a[a.kind == "FN"]
    all_fn = df[(df.prob < 0.5) & (df.label == 1)]
    from src.calibration import logit

    top = np.sort(np.abs(logit(all_fn.prob) - logit(np.array([0.5]))[0]))[::-1][:8]
    assert np.allclose(np.sort(fn.margin.to_numpy())[::-1], top)  # largest-margin errors, not curated


def test_selection_handles_few_errors() -> None:
    df = pd.DataFrame({"node_id": ["a", "b", "c"], "label": [1, 0, 1], "prob": [0.9, 0.1, 0.2], "camera": ""})
    s = GAL.select(df, 0.5, np.random.default_rng(1))
    assert (s.kind == "FN").sum() == 1 and (s.kind == "FP").sum() == 0
