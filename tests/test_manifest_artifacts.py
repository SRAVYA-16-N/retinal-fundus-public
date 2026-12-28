"""CPU checks on the built candidate artefacts (data/manifest.csv, links.csv, build_info.json); no image data needed."""

from __future__ import annotations

import hashlib
import json

import pandas as pd
import pytest

from src.data.build_manifest import assign_splits, invariants
from src.data.links import components, current_reviews
from src.data.paths import REPO_ROOT

DATA = REPO_ROOT / "data"
needs_build = pytest.mark.skipif(not (DATA / "manifest.csv").exists(), reason="data/manifest.csv not built")


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, dtype=str, keep_default_na=False)


@needs_build
def test_outputs_match_recorded_fingerprints() -> None:
    info = json.loads((DATA / "build_info.json").read_text(encoding="utf-8"))
    assert info["status"].startswith("candidate_unapproved")
    for name, digest in info["outputs_sha256_lf"].items():
        data = (DATA / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == digest, name


@needs_build
def test_invariants_and_counts() -> None:
    m = _read("manifest.csv")
    checks = invariants(m)
    assert checks["passed"], checks
    assert len(m) == 5673 and m.node_id.is_unique
    assert m.groupby("dataset").size().to_dict() == {"acrima": 705, "chaksu": 1345, "origa": 650, "papila": 488,
                                                     "refuge2": 2000, "rimone_dl": 485}


@needs_build
def test_groups_equal_recomputed_components() -> None:
    m, links = _read("manifest.csv"), _read("links.csv")
    assert components(m.node_id.tolist(), links) == dict(zip(m.node_id, m.group_id))


@needs_build
def test_only_confirmed_or_uncertain_reviews_appear_as_links() -> None:
    links, reviews = _read("links.csv"), current_reviews(_read("near_duplicate_reviews.csv"))
    pairs = {(a, b): t for a, b, t in zip(links.node_a, links.node_b, links.link_type)}
    for r in reviews.itertuples(index=False):
        t = pairs.get((r.node_a, r.node_b))
        if r.status == "confirmed":
            assert t == "near_duplicate_confirmed"
        elif r.status == "uncertain":
            assert t == "precautionary"
        else:
            assert t is None or t == "precautionary" and r.node_a.startswith("chaksu:P"), (r.review_id, t)


@needs_build
def test_splits_reproduce_from_seed() -> None:
    m = _read("manifest.csv")
    info = json.loads((DATA / "build_info.json").read_text(encoding="utf-8"))
    again, _ = assign_splits(m.assign(split="", split_status=""), info["seed"])
    assert again.split.tolist() == m.split.tolist()


def test_scripts_and_notebook_code_compile() -> None:
    import ast

    for path in sorted((REPO_ROOT / "scripts").glob("*.py")) + sorted((REPO_ROOT / "src").rglob("*.py")):
        ast.parse(path.read_text(encoding="utf-8"), str(path))
    for nb in sorted((REPO_ROOT / "kaggle").glob("*.ipynb")):
        for i, cell in enumerate(json.loads(nb.read_text(encoding="utf-8"))["cells"]):
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                if not src.lstrip().startswith(("!", "%")):
                    ast.parse(src, f"{nb.name}[{i}]")
