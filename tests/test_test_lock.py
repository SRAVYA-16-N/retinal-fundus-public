"""Test lock: no test predictions without --final, a frozen selection and an intact checkpoint; logged first."""

from __future__ import annotations

import json

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

import src.predict as P  # noqa: E402
import src.train as T  # noqa: E402
from tests.test_train import Tiny, _cfg, layout  # noqa: E402,F401


def _complete_run(layout):
    tmp, manifest, roots = layout
    run = T.train(_cfg(epochs=1), tmp / "runs", torch.device("cpu"), manifest_path=manifest, roots=roots,
                  require_frozen=False)
    # the synthetic layout has no test split rows; add some to the manifest for the lock test
    m = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    m.loc[m.split == "val", "split"] = ["val", "val", "test", "test", "test"]
    m.to_csv(manifest, index=False)
    return tmp, manifest, roots, run


def _selection(tmp, run, status="frozen"):
    p = tmp / "sel.yaml"
    p.write_text(f"status: {status}\npurpose: unit test\nruns: [{run.name}]\n", encoding="utf-8")
    return p


def test_requires_final_flag() -> None:
    with pytest.raises(P.TestLockError, match="--final"):
        P.main(["--selection", "x.yaml"])


def test_unfrozen_selection_and_tampered_checkpoint_refused(layout, monkeypatch) -> None:
    monkeypatch.setattr(P, "build_model", lambda cfg: Tiny())
    tmp, manifest, roots, run = _complete_run(layout)
    with pytest.raises(P.TestLockError, match="frozen"):
        P.final_predictions(_selection(tmp, run, "draft"), tmp / "runs", torch.device("cpu"), roots,
                            manifest_path=manifest)
    assert not (tmp / "runs" / "final_log.txt").exists()  # refused before logging or reading data
    with open(run / "best.pt", "ab") as f:
        f.write(b"x")
    with pytest.raises(P.TestLockError, match="differs"):
        P.final_predictions(_selection(tmp, run), tmp / "runs", torch.device("cpu"), roots, manifest_path=manifest)


def test_access_is_logged_before_predicting_and_not_overwritten(layout, monkeypatch) -> None:
    monkeypatch.setattr(P, "build_model", lambda cfg: Tiny())
    tmp, manifest, roots, run = _complete_run(layout)
    sel = _selection(tmp, run)
    out = P.final_predictions(sel, tmp / "runs", torch.device("cpu"), roots, manifest_path=manifest)
    log = [json.loads(l) for l in (tmp / "runs" / "final_log.txt").read_text().splitlines()]
    assert len(log) == 1 and log[0]["runs"] == [run.name] and log[0]["split"] == "test"
    preds = pd.read_parquet(out[0])
    assert len(preds) == 3 and set(preds.split) == {"test"} and preds.node_id.is_unique
    # A different selection may not overwrite existing test predictions.
    sel.write_text(f"status: frozen\npurpose: another purpose\nruns: [{run.name}]\n", encoding="utf-8")
    with pytest.raises(P.TestLockError, match="another selection"):
        P.final_predictions(sel, tmp / "runs", torch.device("cpu"), roots, manifest_path=manifest)
    assert len((tmp / "runs" / "final_log.txt").read_text().splitlines()) == 1


def test_training_has_no_test_access(layout) -> None:
    import inspect

    src = inspect.getsource(T)
    assert 'split="test"' not in src and "split='test'" not in src


def _add_target_rows(tmp, manifest, dataset="rimone_dl", n=3):
    """Copy three images into a second (crop) dataset's test partition of the synthetic manifest."""
    import shutil

    m = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    src = m[m.dataset == "acrima"].head(n)
    new = src.copy()
    (tmp / dataset / "img").mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(src.itertuples()):
        shutil.copy(tmp / "acrima" / r.relative_path, tmp / dataset / r.relative_path)
    new["dataset"], new["split"] = dataset, "test"
    new["node_id"] = [f"{dataset}:{i}" for i in range(n)]
    new["group_id"] = [f"{dataset}_G{i}" for i in range(n)]
    pd.concat([m, new]).to_csv(manifest, index=False)


def test_cross_dataset_predictions_are_locked_logged_and_written_outside_runs(layout, monkeypatch) -> None:
    monkeypatch.setattr(P, "build_model", lambda cfg: Tiny())
    tmp, manifest, roots, run = _complete_run(layout)
    _add_target_rows(tmp, manifest)
    sel = tmp / "sel_c3.yaml"
    sel.write_text(f"status: frozen\npurpose: c3 transfer\nruns: [{run.name}]\ntargets: [rimone_dl]\n", encoding="utf-8")
    out = P.final_predictions(sel, tmp / "runs", torch.device("cpu"), roots, manifest_path=manifest,
                              target_dataset="rimone_dl", pred_root=tmp / "c3_preds")
    assert out == [tmp / "c3_preds" / run.name / "preds_test_rimone_dl.parquet"]
    preds = pd.read_parquet(out[0])
    assert set(preds.dataset) == {"rimone_dl"} and len(preds) == 3 and preds.node_id.is_unique
    assert set(preds.train_dataset) == {"acrima"} and set(preds.target_dataset) == {"rimone_dl"}
    assert not (run / "preds_test_rimone_dl.parquet").exists()  # the run directory is not written
    log = [json.loads(l) for l in (tmp / "runs" / "final_log.txt").read_text().splitlines()]
    assert log[-1]["target_dataset"] == "rimone_dl" and log[-1]["runs"] == [run.name]


def test_cross_dataset_refusals(layout, monkeypatch) -> None:
    monkeypatch.setattr(P, "build_model", lambda cfg: Tiny())
    tmp, manifest, roots, run = _complete_run(layout)
    sel = tmp / "sel_c3.yaml"
    sel.write_text(f"status: frozen\npurpose: c3 transfer\nruns: [{run.name}]\ntargets: [papila]\n", encoding="utf-8")
    kw = dict(manifest_path=manifest, pred_root=tmp / "c3_preds")
    with pytest.raises(P.TestLockError, match="not listed"):
        P.final_predictions(sel, tmp / "runs", torch.device("cpu"), roots, target_dataset="rimone_dl", **kw)
    with pytest.raises(P.TestLockError, match="not an eligible"):
        P.final_predictions(sel, tmp / "runs", torch.device("cpu"), roots, target_dataset="origa", **kw)
    rec = json.loads((run / "config.json").read_text())
    rec["config"]["views"] = "dual"
    (run / "config.json").write_text(json.dumps(rec))
    with pytest.raises(P.TestLockError, match="single-view"):
        P.final_predictions(sel, tmp / "runs", torch.device("cpu"), roots, target_dataset="papila", **kw)
    assert not (tmp / "runs" / "final_log.txt").exists()  # every refusal happens before the access log
