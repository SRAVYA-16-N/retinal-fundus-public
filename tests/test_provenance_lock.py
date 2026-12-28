"""Crop provenance in run fingerprints, and the shared test-access log for localizer/crop commands (CPU)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

import src.predict as P  # noqa: E402
import src.train as T  # noqa: E402
from src.data import crops as C  # noqa: E402
from src.data.datasets import read_manifest  # noqa: E402
from src.models import od_localizer as L  # noqa: E402
from tests.test_train import Tiny, _cfg, layout  # noqa: E402,F401


class TinyDual(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.g, self.l = Tiny(), Tiny()

    def forward(self, g, l):
        return self.g(g) + self.l(l)


class FakeCache:
    def __init__(self, **meta):
        self.meta = {"oracle": False, "rule": "rule", "r": 0.18, "crop_diameters": 2.0, "localizer_sha256": "L",
                     "code_sha256_lf": {"src/data/crops.py": "c"}, **meta}


def _selection(tmp: Path, runs: list[str]) -> Path:
    p = tmp / "sel.yaml"
    p.write_text(f"status: frozen\npurpose: unit test\nruns: [{', '.join(runs)}]\n", encoding="utf-8")
    return p


def test_dual_runs_record_crop_source_and_resume_refuses_another(layout, monkeypatch) -> None:
    tmp, manifest, roots = layout
    glob_run = T.train(_cfg(epochs=1), tmp / "runs", torch.device("cpu"), manifest_path=manifest, roots=roots,
                       require_frozen=False)
    assert "crops" not in json.loads((glob_run / "config.json").read_text())["fingerprints"]["data"]
    monkeypatch.setattr(T, "build_model", lambda cfg: TinyDual())
    cfg = _cfg(views="dual", fusion="gate", epochs=1)
    run = T.train(cfg, tmp / "runs", torch.device("cpu"), manifest_path=manifest, roots=roots, require_frozen=False)
    rec = json.loads((run / "config.json").read_text())
    assert rec["fingerprints"]["data"]["crops"] == {"source": "image_itself"}
    assert torch.load(run / "best.pt", weights_only=False)["fingerprints"]["data"]["crops"] == {"source": "image_itself"}
    rec["fingerprints"]["data"]["crops"] = {"source": "crop_cache", "localizer_sha256": "other"}
    (run / "config.json").write_text(json.dumps(rec))
    with pytest.raises(T.ResumeMismatch, match="data fingerprint"):
        T.train(cfg, tmp / "runs", torch.device("cpu"), manifest_path=manifest, roots=roots, require_frozen=False)


def test_crop_fingerprint_lists_cache_provenance() -> None:
    fp = T.crop_fingerprint(FakeCache(local_sha256="A", n=3))
    assert fp["source"] == "crop_cache" and fp["localizer_sha256"] == "L" and fp["local_sha256"] == "A"
    assert T.crop_fingerprint(None) == {"source": "image_itself"}


def test_test_crops_must_match_training_crops() -> None:
    train = T.crop_fingerprint(FakeCache(local_sha256="train-array"))
    P.check_crop_provenance("r", train, FakeCache(local_sha256="test-array"))  # same rule/localizer: accepted
    P.check_crop_provenance("r", {"source": "image_itself"}, None)  # crop-domain dataset: no cache needed
    for bad, match in [(None, "pass --crop-cache"), (FakeCache(oracle=True), "non-oracle"),
                       (FakeCache(localizer_sha256="X"), "localizer_sha256"), (FakeCache(r=0.2), "r differs")]:
        with pytest.raises(P.TestLockError, match=match):
            P.check_crop_provenance("r", train, bad)
    with pytest.raises(P.TestLockError, match="no crop provenance"):
        P.check_crop_provenance("r", None, FakeCache())


def test_final_predictions_refuse_dual_run_without_matching_crops_before_logging(layout, monkeypatch) -> None:
    tmp, manifest, roots = layout
    monkeypatch.setattr(T, "build_model", lambda cfg: TinyDual())
    run = T.train(_cfg(views="dual", fusion="gate", epochs=1), tmp / "runs", torch.device("cpu"),
                  manifest_path=manifest, roots=roots, require_frozen=False)
    rec = json.loads((run / "config.json").read_text())
    rec["fingerprints"]["data"]["crops"] = T.crop_fingerprint(FakeCache())
    (run / "config.json").write_text(json.dumps(rec))
    with pytest.raises(P.TestLockError, match="pass --crop-cache"):
        P.final_predictions(_selection(tmp, [run.name]), tmp / "runs", torch.device("cpu"), roots,
                            manifest_path=manifest)
    assert not (tmp / "runs" / "final_log.txt").exists()


def test_localizer_test_centres_need_final_selection_and_shared_log() -> None:
    base = ["predict", "--cache512", "unused", "--run", "unused", "--split", "test"]
    for extra in ([], ["--final"], ["--final", "--selection", "s.yaml"]):
        with pytest.raises(P.TestLockError, match="--runs-root"):
            L.main(base + extra)


def _real_ids(split: str, n: int = 2) -> list[str]:
    m = read_manifest()
    return m[(m.dataset == "chaksu") & (m.binary_eligible == "true") & (m.split == split)].node_id.head(n).tolist()


def test_test_crop_builds_are_logged_and_trainval_builds_are_not(tmp_path: Path, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(C, "build_predicted", lambda *a, **k: calls.append("pred") or {"n": 0, "r": 0, "local_sha256": ""})
    monkeypatch.setattr(C, "build_oracle", lambda *a, **k: calls.append("oracle") or {"n": 0, "oracle": True, "local_sha256": ""})
    test_c, tv_c = tmp_path / "centres_test.csv", tmp_path / "centres_val.csv"
    pd.DataFrame({"node_id": _real_ids("test")}).to_csv(test_c, index=False)
    pd.DataFrame({"node_id": _real_ids("val")}).to_csv(tv_c, index=False)
    build = ["build", "--centres", str(test_c), "--ratio", str(tmp_path / "r.json"), "--localizer", "x",
             "--out", str(tmp_path / "crops_test")]
    (tmp_path / "r.json").write_text("{}")
    with pytest.raises(P.TestLockError, match="--final"):
        C.main(build)
    with pytest.raises(P.TestLockError, match="--final"):
        C.main(["oracle", "--out", str(tmp_path / "o"), "--split", "test", "--final"])
    assert calls == [] and not (tmp_path / "runs" / "final_log.txt").exists()
    sel = _selection(tmp_path, ["crops_test"])
    lock = ["--final", "--selection", str(sel), "--runs-root", str(tmp_path / "runs")]
    C.main(build + lock)
    C.main(["oracle", "--out", str(tmp_path / "o"), "--split", "test"] + lock)
    log = [json.loads(l) for l in (tmp_path / "runs" / "final_log.txt").read_text().splitlines()]
    assert calls == ["pred", "oracle"] and [e["purpose"] for e in log] == [
        "predicted test crops", "oracle (ground-truth) test crops, diagnostic"]
    C.main(["build", "--centres", str(tv_c), "--ratio", str(tmp_path / "r.json"), "--localizer", "x",
            "--out", str(tmp_path / "crops_tv")])  # train/val crops: no test access, no log entry
    assert len((tmp_path / "runs" / "final_log.txt").read_text().splitlines()) == 2
    with pytest.raises(SystemExit, match="only for test"):
        C.main(["build", "--centres", str(tv_c), "--ratio", str(tmp_path / "r.json"), "--localizer", "x",
                "--out", str(tmp_path / "crops_tv2"), "--final"])
