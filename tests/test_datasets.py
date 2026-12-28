"""CPU tests for src/data/datasets.py on a synthetic on-disk layout (no real data, no torch)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

cv2 = pytest.importorskip("cv2")
from PIL import Image  # noqa: E402

from src.data.datasets import FundusDataset, ManifestError, collate  # noqa: E402
from src.data.paths import PathResolutionError, load_data_roots  # noqa: E402
from src.data.unify import UNIFIED_COLUMNS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
KEYS = ("chaksu", "refuge2", "origa", "papila", "acrima", "rimone_dl")


def _fundus(h=300, w=400, text=True):
    img = np.zeros((h, w, 3), np.uint8)
    cv2.circle(img, (w // 2, h // 2), int(min(h, w) * 0.45), (150, 80, 60), -1)
    cv2.circle(img, (w // 2 + 50, h // 2), 15, (250, 220, 180), -1)
    if text:
        cv2.putText(img, "Id: 7", (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    disc = np.zeros((h, w), np.uint8)
    cv2.circle(disc, (w // 2 + 50, h // 2), 15, 255, -1)
    return img, disc


def _layout(tmp: Path) -> tuple[Path, pd.DataFrame]:
    rows = []
    for d in KEYS:
        (tmp / d).mkdir(parents=True)

    def add(dataset, image_id, split, label, eligible, fov="full", mask=False, reason=""):
        rel = f"img/{image_id}.png"
        row = {c: "" for c in UNIFIED_COLUMNS}
        p = tmp / dataset / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if fov == "full":
            img, disc = _fundus()
        else:
            img, disc = np.full((120, 120, 3), 140, np.uint8), None
        Image.fromarray(img).save(p)
        if mask:
            mrel = f"mask/{image_id}.png"
            (tmp / dataset / mrel).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(disc).save(tmp / dataset / mrel)
            row["od_mask"] = mrel
        row.update(node_id=f"{dataset}:{image_id}", dataset=dataset, image_id=image_id, relative_path=rel,
                   fov_type=fov, split=split, label=label, binary_eligible=eligible, exclusion_reason=reason,
                   group_id=f"{dataset}_G{image_id}")
        rows.append(row)

    add("chaksu", "a", "train", "1", "true", mask=True)
    add("chaksu", "b", "train", "0", "true", mask=True)
    add("chaksu", "c", "val", "0", "true", mask=True)
    add("chaksu", "x", "", "1", "false", mask=True, reason="precautionary_link_to_source_test")
    add("acrima", "d", "test", "1", "true", fov="crop")
    add("origa", "e", "", "", "false", fov="crop", reason="label_mapping_unverified")
    cfg = tmp / "data.yaml"
    lines = ["local:"] + [f"  {d}: {(tmp / d).as_posix()}" for d in KEYS]
    lines += ["kaggle:"] + [f"  {d}: {(tmp / 'kg' / d).as_posix()}" for d in KEYS]
    cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
    df = pd.DataFrame(rows, columns=UNIFIED_COLUMNS)
    df.to_csv(tmp / "manifest.csv", index=False)
    return cfg, df


def _ds(tmp: Path, **kw) -> FundusDataset:
    cfg, _ = _layout(tmp) if not (tmp / "data.yaml").exists() else (tmp / "data.yaml", None)
    return FundusDataset(tmp / "manifest.csv", roots=load_data_roots("local", cfg), **kw)


def test_eligible_selection_is_explicit_and_complete(tmp_path: Path) -> None:
    ds = _ds(tmp_path)
    assert sorted(ds.rows.node_id) == ["acrima:d", "chaksu:a", "chaksu:b", "chaksu:c"]
    assert ds.selection["manifest_rows"] == 6 and ds.selection["after_eligibility_filter"] == 4
    val = _ds(tmp_path, split="val")
    assert val.rows.node_id.tolist() == ["chaksu:c"]


def test_full_iteration_and_collation_with_optional_masks(tmp_path: Path) -> None:
    ds = _ds(tmp_path)
    items = [ds[i] for i in range(len(ds))]
    b = collate(items)
    assert b["image"].shape == (4, 3, 384, 384) and b["image"].dtype == np.float32
    assert b["label"].dtype == np.int64 and set(b["label"].tolist()) <= {0, 1} and b["label_known"].all()
    assert b["masks"]["od"].shape == (4, 384, 384) and b["masks"]["oc"].shape == (4, 384, 384)
    present = dict(zip(b["node_id"], b["mask_present"]["od"]))
    assert present == {"chaksu:a": True, "chaksu:b": True, "chaksu:c": True, "acrima:d": False}
    assert not b["mask_present"]["oc"].any()
    assert b["masks"]["od"][~b["mask_present"]["od"]].max() == 0
    by = dict(zip(b["node_id"], b["geometry"]))
    assert by["chaksu:a"]["fov_status"] == "ok" and by["acrima:d"]["fov_status"] == "not_applicable_crop"
    assert all(a is None for a in b["augmentation"])


def test_evaluation_is_deterministic_and_training_augments_reproducibly(tmp_path: Path) -> None:
    ev = _ds(tmp_path, split="val")
    assert np.array_equal(ev[0]["image"], ev[0]["image"])
    tr1, tr2 = _ds(tmp_path, split="train", train=True, seed=3), _ds(tmp_path, split="train", train=True, seed=3)
    a, b = tr1[0], tr2[0]
    assert a["augmentation"] is not None and a["augmentation"] == b["augmentation"]
    assert np.array_equal(a["image"], b["image"])
    tr1.set_epoch(1)
    assert tr1[0]["augmentation"] != a["augmentation"]


def test_augmentation_refused_outside_train_and_for_audit(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="split='train'"):
        _ds(tmp_path, split="val", train=True, seed=1)
    with pytest.raises(ManifestError, match="split='train'"):
        _ds(tmp_path, train=True, seed=1)
    with pytest.raises(ManifestError, match="audit"):
        _ds(tmp_path, audit=True, train=True, seed=1)
    with pytest.raises(ManifestError, match="seed"):
        _ds(tmp_path, split="train", train=True)


def test_audit_mode_exposes_unresolved_labels_without_inventing_them(tmp_path: Path) -> None:
    ds = _ds(tmp_path, audit=True, datasets=["origa"])
    item = ds[0]
    assert item["label"] == -1 and item["label_known"] is False
    with pytest.raises(ManifestError, match="empty"):
        _ds(tmp_path, datasets=["origa"])  # no eligible ORIGA rows outside audit


def test_eligible_row_with_unresolved_label_is_rejected(tmp_path: Path) -> None:
    cfg, df = _layout(tmp_path)
    df.loc[df.node_id == "chaksu:a", "label"] = ""
    with pytest.raises(ManifestError, match="without a binary label"):
        FundusDataset(df, roots=load_data_roots("local", cfg))


def test_missing_file_fails_at_construction(tmp_path: Path) -> None:
    cfg, df = _layout(tmp_path)
    (tmp_path / "chaksu" / "img" / "b.png").unlink()
    with pytest.raises(PathResolutionError, match="not found"):
        FundusDataset(df, roots=load_data_roots("local", cfg))


def test_non_binary_mask_is_rejected(tmp_path: Path) -> None:
    cfg, df = _layout(tmp_path)
    Image.fromarray(np.full((300, 400), 128, np.uint8)).save(tmp_path / "chaksu" / "mask" / "a.png")
    ds = FundusDataset(df, roots=load_data_roots("local", cfg), split="train")
    with pytest.raises(ManifestError, match="not binary"):
        ds[ds.rows.node_id.tolist().index("chaksu:a")]


def test_loader_runs_from_another_working_directory(tmp_path: Path) -> None:
    cfg, _ = _layout(tmp_path)
    code = ("from src.data.datasets import FundusDataset, collate\n"
            "from src.data.paths import load_data_roots\n"
            f"ds = FundusDataset(r'{tmp_path / 'manifest.csv'}', roots=load_data_roots('local', r'{cfg}'))\n"
            "b = collate([ds[i] for i in range(len(ds))])\n"
            "print(len(ds), b['image'].shape)\n")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    out = subprocess.run([sys.executable, "-c", code], cwd=elsewhere, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "4 (4, 3, 384, 384)"
