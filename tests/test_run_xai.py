"""XAI driver end to end on a synthetic crop dataset with reference masks (CPU, toy model)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_xai as RX  # noqa: E402
import src.predict as P  # noqa: E402
import src.train as T  # noqa: E402
from src.xai import gradcam as G  # noqa: E402
from tests.test_test_lock import _complete_run  # noqa: E402
from tests.test_train import Tiny, layout  # noqa: E402,F401


def _add_masked_test_rows(tmp: Path, manifest: Path, n: int = 4) -> None:
    m = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    src = m[m.dataset == "acrima"].head(n).copy()
    (tmp / "rimone_dl" / "img").mkdir(parents=True, exist_ok=True)
    (tmp / "rimone_dl" / "mask").mkdir(parents=True, exist_ok=True)
    rows = []
    for i, r in enumerate(src.itertuples()):
        Image.open(tmp / "acrima" / r.relative_path).save(tmp / "rimone_dl" / r.relative_path)
        od = np.zeros((96, 96), np.uint8); od[30:70, 30:70] = 255
        oc = np.zeros((96, 96), np.uint8); oc[40:60, 40:60] = 255
        Image.fromarray(od).save(tmp / "rimone_dl" / "mask" / f"od{i}.png")
        Image.fromarray(oc).save(tmp / "rimone_dl" / "mask" / f"oc{i}.png")
        d = r._asdict(); d.pop("Index")
        d.update(dataset="rimone_dl", split="test", node_id=f"rimone_dl:{i}", group_id=f"rimone_dl_G{i}",
                 od_mask=f"mask/od{i}.png", oc_mask=f"mask/oc{i}.png")
        rows.append(d)
    pd.concat([m, pd.DataFrame(rows)]).to_csv(manifest, index=False)


def test_run_xai_end_to_end_locked_logged_and_valid(layout, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(P, "build_model", lambda cfg: Tiny())
    tmp, manifest, roots, run = _complete_run(layout)
    _add_masked_test_rows(tmp, manifest)
    monkeypatch.setattr(T, "build_model", lambda cfg: Tiny())
    monkeypatch.setattr(G, "target_module", lambda model, name: model.net[1])
    import src.data.datasets as D
    import src.data.paths as DP

    monkeypatch.setattr(D, "DEFAULT_MANIFEST", manifest)
    real_read = D.read_manifest
    monkeypatch.setattr(D, "read_manifest", lambda path=None: real_read(manifest))
    monkeypatch.setattr(DP, "load_data_roots", lambda profile=None, *a: roots)
    sel = tmp / "sel_xai.yaml"
    sel.write_text(f"status: frozen\npurpose: xai test\nruns: [{run.name}]\nxai_datasets: [rimone_dl]\n"
                   f"delins_runs: [{run.name}]\n", encoding="utf-8")
    args = ["--selection", str(sel), "--runs-root", str(tmp / "runs"), "--log-root", str(tmp / "log"),
            "--out", str(tmp / "xai"), "--steps", "4", "--random-orders", "2", "--batch", "2", "--tag", "t"]
    with pytest.raises(P.TestLockError, match="--final"):
        RX.main(args)
    assert not (tmp / "log" / "final_log.txt").exists()
    with pytest.raises(P.TestLockError, match="not in the frozen selection"):
        RX.main(["--final", *args, "--runs", "someone_else"])
    assert RX.main(["--final", *args]) == 0
    log = [json.loads(l) for l in (tmp / "log" / "final_log.txt").read_text().splitlines()]
    assert len(log) == 1 and log[0]["xai_datasets"] == ["rimone_dl"] and log[0]["runs"] == [run.name]
    df = pd.read_csv(tmp / "xai" / "xai_metrics_t.csv")
    assert len(df) == 4 and df.map_finite.all() and set(df.dataset) == {"rimone_dl"}
    assert {"od_mass_ratio", "od_enrichment", "od_pointing_hit", "oc_mass_ratio"} <= set(df.columns)
    assert np.allclose(df.od_area_ratio, 40 * 40 / 96 / 96, atol=0.05)  # mask carried through the geometry
    di = [json.loads(l) for l in (tmp / "xai" / "delins_t.jsonl").read_text().splitlines()]
    assert len(di) == 4 and all(len(d["deletion"]["curve"]) == 5 for d in di)
    npz = np.load(tmp / "xai" / "cams" / f"{run.name}__rimone_dl.npz")
    assert len(npz["node_id"]) == 4 and npz["cam_lowres"].ndim == 3
    meta = json.loads((tmp / "xai" / "xai_meta_t.json").read_text())
    assert meta["all_maps_finite"] and meta["checkpoint_sha256"][run.name]
