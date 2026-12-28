"""Real torch DataLoader + collate_torch integration on the actual frozen manifest and source images.

Checkpoint 2 prerequisite A. Skips (= unverified) when torch or the local source data are unavailable.
Uses a small deterministic, label-independent subset: the first rows by node_id of every eligible
dataset x split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from src.data.datasets import DEFAULT_MANIFEST, MASK_NAMES, FundusDataset, read_manifest  # noqa: E402
from src.data.loader import make_loader, to_device  # noqa: E402
from src.data.paths import load_data_roots  # noqa: E402

DATASETS = ("chaksu", "papila", "acrima", "rimone_dl")
PER_CELL = 3  # rows per dataset x split


@pytest.fixture(scope="module")
def subset() -> pd.DataFrame:
    if not DEFAULT_MANIFEST.exists():
        pytest.skip("data/manifest.csv missing")
    roots = load_data_roots("local")
    try:
        roots.check_roots()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"local source data unavailable: {e}")
    m = read_manifest()
    e = m[m.binary_eligible == "true"].sort_values("node_id")
    parts = [e[(e.dataset == d) & (e.split == s)].head(PER_CELL) for d in DATASETS for s in ("train", "val", "test")]
    # Add one Chaksu row per camera to the validation subset so all three cameras are exercised.
    cams = [e[(e.dataset == "chaksu") & (e.split == "val") & (e.camera == c)].head(1) for c in ("Bosch", "Forus", "Remidio")]
    sub = pd.concat(parts + cams).drop_duplicates("node_id")
    # Keep the full manifest's ineligible rows out; FundusDataset filtering is tested separately.
    return pd.concat([sub, m[m.binary_eligible != "true"].head(5)])


def _ds(subset, split, **kw):
    return FundusDataset(subset, split=split, roots=load_data_roots("local"), **kw)


def _collect(loader):
    batches = list(loader)
    ids = [n for b in batches for n in b["node_id"]]
    return batches, ids


def test_eval_batches_shapes_dtypes_partial_and_complete(subset) -> None:
    ds = _ds(subset, "val")
    n = len(ds)
    loader = make_loader(ds, batch_size=5, shuffle=False, seed=0)
    batches, ids = _collect(loader)
    assert [len(b["node_id"]) for b in batches] == [5] * (n // 5) + ([n % 5] if n % 5 else [])
    assert ids == ds.rows.node_id.tolist()  # stable order, nothing dropped or duplicated
    for b in batches:
        k = len(b["node_id"])
        x = b["image"]
        assert isinstance(x, torch.Tensor) and x.dtype == torch.float32 and tuple(x.shape) == (k, 3, 384, 384)
        assert torch.isfinite(x).all() and -2.2 < float(x.min()) and float(x.max()) < 2.7
        assert b["label"].dtype == torch.int64 and set(b["label"].tolist()) <= {0, 1}
        assert b["label_known"].dtype == torch.bool and bool(b["label_known"].all())
        for name in MASK_NAMES:
            assert b["masks"][name].dtype == torch.uint8 and tuple(b["masks"][name].shape) == (k, 384, 384)
            assert b["mask_present"][name].dtype == torch.bool
        assert all(g["fov_status"] in ("ok", "not_applicable_crop") for g in b["geometry"])
        assert all(a is None for a in b["augmentation"])
    assert set(subset[subset.split == "val"].dataset) <= {d for b in batches for d in b["dataset"]}


def test_optional_masks_present_only_where_annotated(subset) -> None:
    ds = _ds(subset, "train")
    batches, _ = _collect(make_loader(ds, batch_size=4, shuffle=False, seed=0))
    for b in batches:
        for i, d in enumerate(b["dataset"]):
            present = {name: bool(b["mask_present"][name][i]) for name in MASK_NAMES}
            expected = d in ("chaksu", "rimone_dl")  # PAPILA has contours only (not rasterised); ACRIMA none
            assert present == {"od": expected, "oc": expected}, (d, present)
            for name in MASK_NAMES:
                vals = set(torch.unique(b["masks"][name][i]).tolist())
                assert vals <= {0, 255}
                if not expected:
                    assert vals == {0}


def test_workers_do_not_change_evaluation_tensors(subset) -> None:
    ds = _ds(subset, "test")
    b0, ids0 = _collect(make_loader(ds, batch_size=4, shuffle=False, seed=0, num_workers=0))
    b2, ids2 = _collect(make_loader(ds, batch_size=4, shuffle=False, seed=0, num_workers=2))
    assert ids0 == ids2
    for x, y in zip(b0, b2):
        assert torch.equal(x["image"], y["image"]) and torch.equal(x["label"], y["label"])


def test_training_shuffle_and_augmentation_are_seeded_and_cover_every_row(subset) -> None:
    ds = _ds(subset, "train", train=True, seed=11)
    n = len(ds)
    a, ida = _collect(make_loader(ds, batch_size=4, shuffle=True, seed=11, epoch=0))
    b, idb = _collect(make_loader(ds, batch_size=4, shuffle=True, seed=11, epoch=0, num_workers=2))
    c, idc = _collect(make_loader(ds, batch_size=4, shuffle=True, seed=11, epoch=1))
    assert sorted(ida) == sorted(ds.rows.node_id) and len(ida) == n  # every row exactly once
    assert ida == idb and ida != idc  # order reproducible per (seed, epoch); changes with epoch
    for x, y in zip(a, b):  # workers: identical augmented tensors
        assert torch.equal(x["image"], y["image"])
        assert x["augmentation"] == y["augmentation"]
    aug0 = {i: g for bt in a for i, g in zip(bt["node_id"], bt["augmentation"])}
    aug1 = {i: g for bt in c for i, g in zip(bt["node_id"], bt["augmentation"])}
    assert all(aug0[i] is not None for i in aug0) and any(aug0[i] != aug1[i] for i in aug0)


def test_augmentation_refused_outside_train_and_persistent_workers_refused(subset) -> None:
    with pytest.raises(Exception, match="split='train'"):
        _ds(subset, "val", train=True, seed=1)
    with pytest.raises(ValueError, match="persistent"):
        make_loader(_ds(subset, "val"), batch_size=2, shuffle=False, seed=0, num_workers=2, persistent_workers=True)


def test_device_transfer_keeps_values(subset) -> None:
    ds = _ds(subset, "val")
    batch = next(iter(make_loader(ds, batch_size=3, shuffle=False, seed=0, pin_memory=False)))
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    moved = to_device(batch, device)
    assert moved["image"].device.type == device.type and moved["masks"]["od"].device.type == device.type
    assert torch.equal(moved["image"].cpu(), batch["image"]) and moved["node_id"] == batch["node_id"]


def test_eval_tensors_match_checkpoint1_reference_hashes(subset) -> None:
    """Loader output through torch equals the Kaggle-validated numpy tensors (same SHA-256 as items.csv)."""
    import hashlib
    from pathlib import Path

    ref_path = Path(r"data/raw/Dataset_Preparation_Review/checkpoint1_kaggle_reference/reference_items.csv")
    if not ref_path.exists():
        pytest.skip("Checkpoint 1 reference not available")
    ref = pd.read_csv(ref_path, dtype=str).set_index("node_id")
    ds = _ds(subset, "val")
    for b in make_loader(ds, batch_size=4, shuffle=False, seed=0):
        for i, nid in enumerate(b["node_id"]):
            digest = hashlib.sha256(np.ascontiguousarray(b["image"][i].numpy()).tobytes()).hexdigest()
            assert digest == ref.at[nid, "tensor_sha256"], nid
