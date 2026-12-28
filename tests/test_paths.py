"""CPU tests for src/data/paths.py using temporary fixture layouts (no real data needed)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("yaml")

from src.data.paths import PathResolutionError, load_data_roots


def _touch(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")
    return p


def _config(tmp: Path, kaggle_rimone_map: bool = True) -> Path:
    roots = {d: tmp / "kaggle" / d for d in ("chaksu", "refuge2", "origa", "papila", "acrima", "rimone_dl")}
    lines = ["local:"] + [f"  {d}: {(tmp / 'local' / d).as_posix()}" for d in roots]
    lines += ["kaggle:"] + [f"  {d}: {p.as_posix()}" for d, p in roots.items()]
    if kaggle_rimone_map:
        lines += ["prefix_maps:", "  kaggle:", "    rimone_dl:",
                  '      "RIM-ONE_DL_images/": "RIM-ONE_DL_images/RIM-ONE_DL_images/"',
                  '      "RIM-ONE_DL_reference_segmentations/": "RIM-ONE_DL_reference_segmentations/RIM-ONE_DL_reference_segmentations/"']
    cfg = tmp / "data.yaml"
    cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cfg


def test_rimone_kaggle_wrapper_is_mapped_explicitly(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    real = _touch(tmp_path / "kaggle/rimone_dl/RIM-ONE_DL_images/RIM-ONE_DL_images/partitioned_randomly/test_set/normal/r1_Im002.png")
    roots = load_data_roots("kaggle", cfg)
    assert roots.resolve("rimone_dl", "RIM-ONE_DL_images/partitioned_randomly/test_set/normal/r1_Im002.png") == real


def test_rimone_without_map_fails_instead_of_searching(tmp_path: Path) -> None:
    cfg = _config(tmp_path, kaggle_rimone_map=False)
    _touch(tmp_path / "kaggle/rimone_dl/RIM-ONE_DL_images/RIM-ONE_DL_images/x/a.png")
    roots = load_data_roots("kaggle", cfg)
    with pytest.raises(PathResolutionError, match="not found"):
        roots.resolve("rimone_dl", "RIM-ONE_DL_images/x/a.png")


def test_ambiguous_layout_is_rejected(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    _touch(tmp_path / "kaggle/rimone_dl/RIM-ONE_DL_images/RIM-ONE_DL_images/x/a.png")
    _touch(tmp_path / "kaggle/rimone_dl/RIM-ONE_DL_images/x/a.png")
    roots = load_data_roots("kaggle", cfg)
    with pytest.raises(PathResolutionError, match="ambiguous"):
        roots.resolve("rimone_dl", "RIM-ONE_DL_images/x/a.png")


def test_refuge2_nested_internal_csv_and_chaksu_prefix_resolve_by_plain_join(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    csv = _touch(tmp_path / "kaggle/refuge2/Refuge2_data/Refuge2_data/Train.csv")
    img = _touch(tmp_path / "kaggle/chaksu/Chaksu_Originals_Subset/Test/1.0_Original_Fundus_Images/Bosch/P10_Image2.JPG")
    roots = load_data_roots("kaggle", cfg)
    assert roots.resolve("refuge2", "Refuge2_data/Refuge2_data/Train.csv") == csv
    assert roots.resolve("chaksu", "Chaksu_Originals_Subset/Test/1.0_Original_Fundus_Images/Bosch/P10_Image2.JPG") == img


@pytest.mark.parametrize("bad", ["", "/abs/path.png", "../escape.png", "a/../../b.png", "C:/x.png", "a\\b.png"])
def test_non_relative_paths_rejected(tmp_path: Path, bad: str) -> None:
    roots = load_data_roots("kaggle", _config(tmp_path))
    with pytest.raises(PathResolutionError):
        roots.resolve("acrima", bad)


def test_missing_roots_and_unknown_profile(tmp_path: Path) -> None:
    roots = load_data_roots("local", _config(tmp_path))
    with pytest.raises(PathResolutionError, match="missing dataset roots"):
        roots.check_roots()
    with pytest.raises(PathResolutionError, match="unknown data profile"):
        load_data_roots("cloud", _config(tmp_path))


def test_placeholder_root_rejected(tmp_path: Path) -> None:
    cfg = tmp_path / "data.yaml"
    cfg.write_text("local:\n  acrima: data/raw/acrima\nkaggle:\n  acrima: /kaggle/input/<acrima-slug>\n", encoding="utf-8")
    with pytest.raises(PathResolutionError, match="not a configured path"):
        load_data_roots("kaggle", cfg)


def test_profile_from_environment_and_cwd_independence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _config(tmp_path)
    monkeypatch.setenv("DATA_PROFILE", "kaggle")
    monkeypatch.chdir(tmp_path)
    roots = load_data_roots(config_path=cfg)
    assert roots.profile == "kaggle"
    assert roots.root("acrima").is_absolute()


def test_repository_config_loads_both_profiles() -> None:
    for profile in ("local", "kaggle"):
        roots = load_data_roots(profile)
        assert set(roots.roots) == {"chaksu", "refuge2", "origa", "papila", "acrima", "rimone_dl"}


RIMONE_IMAGE = "RIM-ONE_DL_images/partitioned_randomly/training_set/normal/r1_Im001.png"
RIMONE_MASK = "RIM-ONE_DL_reference_segmentations/normal/r1_Im001-1-Disc-T.png"


def test_repository_rimone_rule_maps_only_on_kaggle() -> None:
    """The committed config rewrites RIM-ONE-DL prefixes for the Kaggle profile only."""
    kaggle = load_data_roots("kaggle")
    root = kaggle.root("rimone_dl")
    assert kaggle.candidate("rimone_dl", RIMONE_IMAGE) == root / "RIM-ONE_DL_images" / "RIM-ONE_DL_images" / \
        "partitioned_randomly" / "training_set" / "normal" / "r1_Im001.png"
    assert kaggle.candidate("rimone_dl", RIMONE_MASK) == root / "RIM-ONE_DL_reference_segmentations" / \
        "RIM-ONE_DL_reference_segmentations" / "normal" / "r1_Im001-1-Disc-T.png"
    # Other datasets and the local profile are not rewritten.
    assert kaggle.candidate("acrima", "Database/Images/Im001_ACRIMA.jpg") == \
        kaggle.root("acrima") / "Database" / "Images" / "Im001_ACRIMA.jpg"
    local = load_data_roots("local")
    assert local.candidate("rimone_dl", RIMONE_IMAGE) == local.root("rimone_dl") / "RIM-ONE_DL_images" / \
        "partitioned_randomly" / "training_set" / "normal" / "r1_Im001.png"


def test_repository_rimone_rule_resolves_real_local_files() -> None:
    local = load_data_roots("local")
    if not local.root("rimone_dl").is_dir():
        pytest.skip("local RIM-ONE-DL data not available")
    assert local.resolve("rimone_dl", RIMONE_IMAGE).is_file()
    assert local.resolve("rimone_dl", RIMONE_MASK).is_file()
