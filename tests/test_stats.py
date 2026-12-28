"""Cluster bootstrap: whole clusters, labels kept, strata preserved, paired draws, undefined counts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import metrics as M
from src import stats as S


def _df():
    rows = []
    # 6 singleton negatives, 3 singleton positives, 2 mixed pairs, 1 positive pair
    for i in range(6):
        rows.append(("g%d" % i, 0))
    for i in range(6, 9):
        rows.append(("g%d" % i, 1))
    for g in ("m1", "m2"):
        rows += [(g, 0), (g, 1)]
    rows += [("pp", 1), ("pp", 1)]
    df = pd.DataFrame(rows, columns=["group_id", "label"])
    rng = np.random.default_rng(0)
    df["a"] = np.clip(df.label * 0.4 + rng.random(len(df)) * 0.6, 0, 1)
    df["b"] = np.clip(df.label * 0.2 + rng.random(len(df)) * 0.8, 0, 1)
    return df


def test_replicates_keep_whole_clusters_and_stratum_sizes() -> None:
    df = _df()
    strata = S.cluster_strata(df)
    assert {k: len(v) for k, v in strata.items()} == {"all_negative": 6, "all_positive": 4, "mixed": 2}
    for idx in S.replicate_indices(df, B=50, seed=1):
        # every mixed cluster contributes both its rows together, each with its own label
        counts = pd.Series(df.group_id.to_numpy()[idx]).value_counts()
        for g in ("m1", "m2", "pp"):
            if g in counts:
                assert counts[g] % 2 == 0
        n_mixed_draws = sum(counts.get(g, 0) // 2 for g in ("m1", "m2"))
        assert n_mixed_draws == 2  # two mixed clusters drawn per replicate


def test_paired_bootstrap_is_reproducible_and_consistent() -> None:
    df = _df()
    r1 = S.bootstrap(df, ["a", "b"], M.roc_auc, B=200, seed=5, pairs=[("a", "b")])
    r2 = S.bootstrap(df, ["a", "b"], M.roc_auc, B=200, seed=5, pairs=[("a", "b")])
    assert r1 == r2
    assert r1["a - b"]["estimate"] == r1["a"]["estimate"] - r1["b"]["estimate"]
    for k in ("a", "b", "a - b"):
        assert r1[k]["ci_low"] <= r1[k]["ci_high"] and r1[k]["undefined_replicates"] == 0
    assert r1["_design"]["clusters"]["mixed"] == 2


def test_undefined_replicates_are_counted() -> None:
    df = pd.DataFrame({"group_id": ["x", "y"], "label": [0, 1], "a": [0.2, 0.8]})
    r = S.bootstrap(df, ["a"], M.roc_auc, B=100, seed=0)
    # strata keep one negative and one positive cluster in every replicate -> AUC always defined
    assert r["a"]["undefined_replicates"] == 0
    single = pd.DataFrame({"group_id": ["x", "y"], "label": [1, 1], "a": [0.2, 0.8]})
    r = S.bootstrap(single, ["a"], M.roc_auc, B=20, seed=0)
    assert r["a"]["undefined_replicates"] == 20
