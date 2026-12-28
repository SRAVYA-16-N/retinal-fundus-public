"""Evaluation layer: per-seed vs ensemble separation, thresholds from validation, pairing, test lock."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import evaluate as E
from src import metrics as M
from src.data.datasets import read_manifest


@pytest.fixture(scope="module")
def manifest():
    return read_manifest()


def _write_runs(tmp: Path, manifest, n_seeds=3, shift=0.0):
    ch = manifest[(manifest.dataset == "chaksu") & (manifest.binary_eligible == "true")]
    runs = []
    for s in range(n_seeds):
        d = tmp / f"run{shift}_{s}"
        d.mkdir(parents=True)
        rng = np.random.default_rng(s + int(shift * 100))
        for split in ("val", "test"):
            rows = ch[ch.split == split]
            y = rows.label.astype(int).to_numpy()
            p = np.clip(0.25 + 0.3 * y + shift + rng.normal(0, 0.2, len(y)), 0.001, 0.999)
            pd.DataFrame({"node_id": rows.node_id, "dataset": "chaksu", "label": y, "prob": p}).to_parquet(
                d / f"preds_{split}.parquet")
        runs.append(d)
    return runs


def test_per_seed_and_ensemble_are_separate(tmp_path, manifest) -> None:
    runs = _write_runs(tmp_path, manifest)
    res, ens = E.evaluate_group(runs, "test", manifest, bootstrap_B=200)
    assert len(res["per_seed"]) == 3 and res["seed_summary"]["roc_auc"]["n_seeds"] == 3
    # each seed's threshold comes from its own validation predictions
    v0 = pd.read_parquet(runs[0] / "preds_val.parquet")
    expected = M.youden_threshold(v0.label, v0.prob)["threshold"]
    assert res["per_seed"][0]["threshold"] == expected == res["per_seed"][0]["threshold_provenance"]["threshold"]
    # ensemble = mean probability; its AUC is computed on the averaged predictions
    t = [pd.read_parquet(r / "preds_test.parquet").set_index("node_id").prob for r in runs]
    mean = pd.concat(t, axis=1).mean(axis=1).loc[ens.node_id]
    assert np.allclose(ens.prob, mean.to_numpy())
    assert res["ensemble"]["roc_auc"] == pytest.approx(M.roc_auc(ens.label, ens.prob))
    assert res["ensemble"]["n"] == 336 and res["exact_duplicate_sensitivity"]["chaksu"]["n_sensitivity"] == 335
    assert set(res["per_camera"]) == {"Bosch", "Forus", "Remidio"}
    assert res["ensemble"]["roc_auc_ci"]["ci_low"] <= res["ensemble"]["roc_auc_ci"]["ci_high"]


def test_paired_delta_uses_shared_replicates(tmp_path, manifest) -> None:
    a = E.evaluate_group(_write_runs(tmp_path / "a", manifest, shift=0.0), "test", manifest, bootstrap_B=100)[1]
    b = E.evaluate_group(_write_runs(tmp_path / "b", manifest, shift=0.05), "test", manifest, bootstrap_B=100)[1]
    r = E.paired_delta(a, b, "A", "B", B=100)
    assert r["delta_auc"]["estimate"] == pytest.approx(M.roc_auc(a.label, a.prob) - M.roc_auc(b.label, b.prob))
    assert r["hypothesis_test"].startswith("none")


def test_mismatched_seed_files_refused(tmp_path, manifest) -> None:
    runs = _write_runs(tmp_path, manifest, n_seeds=2)
    p = pd.read_parquet(runs[1] / "preds_test.parquet").iloc[1:]
    p.to_parquet(runs[1] / "preds_test.parquet")
    with pytest.raises(ValueError, match="different images"):
        E.evaluate_group(runs, "test", manifest, bootstrap_B=10)


def test_cli_test_split_requires_final() -> None:
    from src.predict import TestLockError

    with pytest.raises(TestLockError):
        E.main(["--group", "A=x", "--split", "test", "--out", "x.json"])
