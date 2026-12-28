"""Localizer heatmaps/decoding/model, crop geometry, oracle isolation and stale crop caches (CPU)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from src.data import crops as C  # noqa: E402
from src.data.datasets import FundusDataset, ManifestError  # noqa: E402
from src.data.paths import load_data_roots  # noqa: E402
from src.models import od_localizer as L  # noqa: E402
from tests.test_datasets import _layout  # noqa: E402


@pytest.mark.parametrize("cx,cy", [(100.0, 300.0), (255.5, 255.5), (7.0, 500.0), (401.3, 22.8)])
def test_heatmap_target_decodes_to_its_centre(cx, cy) -> None:
    d = L.decode(L.gaussian_target(cx, cy))
    assert abs(d["x"] - cx) < 0.6 and abs(d["y"] - cy) < 0.6 and d["peak"] > 0.8 and not d["low_confidence"]
    assert L.decode(np.zeros((L.GRID, L.GRID)))["low_confidence"]


def test_localizer_shapes_and_gradients() -> None:
    m = L.ODLocalizer(pretrained=False)
    x = torch.randn(2, 3, 512, 512)
    h = m(x)
    assert h.shape == (2, 128, 128) and torch.isfinite(h).all()
    torch.nn.functional.mse_loss(h, torch.zeros_like(h)).backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)


def test_crop_square_geometry_and_padding() -> None:
    img = np.zeros((300, 400, 3), np.uint8)
    img[150, 200] = 255  # marker at (x=200, y=150)
    crop, info = C.crop_square(img, 200, 150, 100, out=100)
    assert crop[50, 50].max() == 255 and info["fraction_inside_image"] == 1.0 and info["scale"] == 1.0
    edge, info2 = C.crop_square(img, 5, 5, 100, out=100)  # mostly outside -> zero padding
    assert info2["fraction_inside_image"] < 0.4 and edge[:40, :40].max() == 0
    # mapping a crop pixel back to native coordinates
    u, v = 50, 50
    assert info["x0"] + u / info["scale"] == pytest.approx(200, abs=1) and info["y0"] + v / info["scale"] == pytest.approx(150, abs=1)


def _fake_cache(tmp: Path, ids, oracle: bool) -> Path:
    out = tmp / ("oracle" if oracle else "pred")
    crops = [np.full((C.OUT_SIZE, C.OUT_SIZE, 3), 77, np.uint8) for _ in ids]
    C._write_cache(out, list(ids), crops, [{"source": "x"} for _ in ids], {"oracle": oracle})
    return out


def test_oracle_crops_isolated_from_training_and_default_use(tmp_path: Path) -> None:
    cfg, df = _layout(tmp_path)
    roots = load_data_roots("local", cfg)
    full = df[df.fov_type == "full"].node_id.tolist()
    oracle = C.CropCacheReader(_fake_cache(tmp_path, full, True))
    pred = C.CropCacheReader(_fake_cache(tmp_path, full, False))
    with pytest.raises(ManifestError, match="oracle"):
        FundusDataset(df, roots=roots, local_cache=oracle)
    with pytest.raises(ManifestError, match="never be used for training"):
        FundusDataset(df, split="train", train=True, seed=1, roots=roots, local_cache=oracle, allow_oracle=True)
    ds = FundusDataset(df, split="val", roots=roots, local_cache=oracle, allow_oracle=True)  # evaluation only
    assert ds[0]["local"].shape == (3, 384, 384)
    ok = FundusDataset(df, roots=roots, local_cache=pred)
    items = [ok[i] for i in range(len(ok))]
    for it in items:
        if it["fov_type"] == "crop":  # crop-domain rows: local view is the image itself
            assert np.array_equal(it["local"], it["image"]) and it["local_info"]["source"].startswith("image_itself")
        else:
            assert it["local_info"]["source"] == "x"


def test_training_augmentation_applies_same_parameters_to_local_view(tmp_path: Path) -> None:
    cfg, df = _layout(tmp_path)
    roots = load_data_roots("local", cfg)
    crop_rows = df[(df.fov_type == "crop")]
    df.loc[crop_rows.index, "split"] = "train"
    pred = C.CropCacheReader(_fake_cache(tmp_path, df[df.fov_type == "full"].node_id.tolist(), False))
    ds = FundusDataset(df, split="train", train=True, seed=5, roots=roots, local_cache=pred)
    for i in range(len(ds)):
        it = ds[i]
        if it["fov_type"] == "crop":
            assert np.array_equal(it["local"], it["image"])  # same augmentation on identical source image


def test_stale_crop_cache_refused(tmp_path: Path) -> None:
    out = _fake_cache(tmp_path, ["chaksu:a"], False)
    meta = json.loads((out / "meta.json").read_text())
    meta["code_sha256_lf"]["src/data/crops.py"] = "0" * 64
    (out / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(C.StaleCropCache, match="code changed"):
        C.CropCacheReader(out)
    out2 = _fake_cache(tmp_path / "b", ["chaksu:a"], False)
    with pytest.raises(C.StaleCropCache, match="localizer_sha256"):
        C.CropCacheReader(out2, expected={"localizer_sha256": "abc"})


def test_full_fundus_local_view_without_crop_cache_is_refused(tmp_path: Path) -> None:
    cfg, df = _layout(tmp_path)
    with pytest.raises(ManifestError, match="need a crop cache"):
        FundusDataset(df, roots=load_data_roots("local", cfg), local_view=True)
