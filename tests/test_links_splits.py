"""CPU tests for dependence links, components, unified labels and grouped split proposals (synthetic data)."""

from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("numpy")

from src.data import links as L
from src.data.splits import check_no_group_overlap, propose_split
from src.data.unify import UNIFIED_COLUMNS, unify_dataset


def _links(rows):
    return L.build_links(rows)


def test_components_are_deterministic_and_within_dataset_only() -> None:
    nodes = ["a:1", "a:2", "a:3", "b:1", "b:2"]
    links = _links([
        dict(node_a="a:1", node_b="a:2", scope="within", link_type="exact_duplicate", evidence="e",
             source_reference="s", reviewer="", review_date=""),
        dict(node_a="a:3", node_b="b:1", scope="cross", link_type="exact_duplicate", evidence="e",
             source_reference="s", reviewer="", review_date=""),
    ])
    g1 = L.components(nodes, links)
    g2 = L.components(list(reversed(nodes)), links)
    assert g1 == g2
    assert g1["a:1"] == g1["a:2"] == "a_G00001"
    assert g1["a:3"] != g1["b:1"]  # cross-dataset link never merges groups
    assert L.group_basis(g1, links)[g1["a:1"]] == "exact_duplicate"
    assert L.group_basis(g1, links)[g1["a:3"]] == "singleton"


def test_links_reject_self_links_unknown_types_and_repeats() -> None:
    base = dict(scope="within", evidence="e", source_reference="s", reviewer="", review_date="")
    with pytest.raises(ValueError):
        _links([dict(node_a="a:1", node_b="a:1", link_type="exact_duplicate", **base)])
    with pytest.raises(ValueError):
        _links([dict(node_a="a:1", node_b="a:2", link_type="same_person_guess", **base)])
    with pytest.raises(ValueError):
        _links([dict(node_a="a:1", node_b="a:2", link_type="exact_duplicate", **base)] * 2)


def _review(**kw) -> dict:
    row = dict(schema_version="2", review_id="r1", node_a="a:2", node_b="a:1", scope="within", phash_distance="2",
               orb_inliers="90", status="confirmed", method="visual_disc_detail", evidence="same vessels",
               reviewer="Claude (visual)", review_date="2026-10-16", supersedes="")
    row.update(kw)
    return row


def test_only_confirmed_reviews_create_near_duplicate_links() -> None:
    out = L.reviewed_near_duplicate_links(pd.DataFrame([_review()]))
    assert len(out) == 1 and out[0]["node_a"] == "a:1" and out[0]["link_type"] == "near_duplicate_confirmed"
    for status, method in (("candidate", "orb_screen"), ("provisional", "visual_thumbnail"),
                           ("rejected", "visual_disc_detail"), ("uncertain", "visual_disc_detail")):
        assert L.reviewed_near_duplicate_links(pd.DataFrame([_review(status=status, method=method)])) == []


@pytest.mark.parametrize("bad", [
    dict(method="orb_screen"),                       # ORB score cannot confirm
    dict(method="visual_thumbnail"),                 # thumbnails cannot confirm
    dict(status="rejected", method="orb_screen"),    # ORB-only rejection is not a visual rejection
    dict(status="accepted"),                         # v1 vocabulary is not accepted
    dict(reviewer=""),                               # confirmation needs a reviewer
    dict(review_date=""),
    dict(reviewer="Claude (provisional, not user-confirmed)"),
    dict(node_b="1"),                                # endpoints must be namespaced
    dict(schema_version="1"),
])
def test_gate_rejects_records_that_would_bypass_confirmation(bad: dict) -> None:
    with pytest.raises(ValueError):
        L.reviewed_near_duplicate_links(pd.DataFrame([_review(**bad)]))


def test_v1_provisional_decision_file_is_refused() -> None:
    v1 = pd.DataFrame([dict(node_a="a:1", node_b="a:2", decision="accepted", review_method="visual_300px+orb",
                            evidence="e", reviewer="Claude (provisional, not user-confirmed)", review_date="2026-10-15")])
    with pytest.raises(ValueError, match="schema v2"):
        L.reviewed_near_duplicate_links(v1)


def test_superseded_reviews_are_history_and_uncertain_needs_explicit_policy() -> None:
    old = _review(review_id="r1", status="provisional", method="visual_thumbnail")
    new = _review(review_id="r2", status="uncertain", supersedes="r1")
    df = pd.DataFrame([old, new])
    assert L.reviewed_near_duplicate_links(df) == []  # uncertain is reported, not linked, by default
    pre = L.reviewed_near_duplicate_links(df, uncertain_policy="precautionary")
    assert [x["link_type"] for x in pre] == ["precautionary"]
    with pytest.raises(ValueError, match="more than one current"):
        L.reviewed_near_duplicate_links(pd.DataFrame([old, _review(review_id="r3")]))
    with pytest.raises(ValueError, match="uncertain_policy"):
        L.reviewed_near_duplicate_links(df, uncertain_policy="drop")


def _origa_row(i: int, raw: str) -> dict:
    return dict(dataset="ORIGA", image_id=f"{i:03d}", relative_path=f"ORIGA/train/{i:03d}.jpg", label="",
                patient_id="", eye="", camera="", fov_type="optic_disc_crop", od_mask="", oc_mask="", split="",
                source_split="train", source_label=raw, source_csv="ORIGA_train.csv", source_label_column="glaucoma",
                label_status="mapping_unverified", source_url="u", source_version="v1", fov_evidence="x")


def test_unresolved_labels_are_blank_and_ineligible() -> None:
    u = unify_dataset("origa", pd.DataFrame([_origa_row(1, "1"), _origa_row(2, "0")]), "m.csv")
    assert list(u.columns) == UNIFIED_COLUMNS
    assert (u.label == "").all() and (u.binary_eligible == "false").all()
    assert (u.source_label.tolist() == ["1", "0"])
    assert (u.exclusion_reason == "label_mapping_unverified").all()


def _synthetic(dataset: str, n_groups: int, pos_every: int, pair_every: int = 0) -> pd.DataFrame:
    rows = []
    for g in range(n_groups):
        size = 2 if pair_every and g % pair_every == 0 else 1
        for k in range(size):
            row = {c: "" for c in UNIFIED_COLUMNS}
            row.update(dataset=dataset, node_id=f"{dataset}:{g}_{k}", group_id=f"{dataset}_G{g:05d}",
                       label="1" if g % pos_every == 0 else "0", binary_eligible="true")
            rows.append(row)
    return pd.DataFrame(rows)


def test_split_is_deterministic_grouped_and_reports_counts() -> None:
    df = _synthetic("acrima", 300, pos_every=3, pair_every=7)
    r1 = propose_split(df, "acrima", seed=1)
    r2 = propose_split(df, "acrima", seed=1)
    assert r1.assignment == r2.assignment
    df["split"] = df.node_id.map(r1.assignment)
    assert check_no_group_overlap(df) == []
    parts = r1.report["partitions"]
    assert sum(p["images"] for p in parts.values()) == len(df)
    assert all(p["share_ok"] for p in parts.values())


def test_seed_changes_which_groups_move_but_not_aggregate_counts() -> None:
    """Documents why a multi-candidate search adds nothing: counts depend on group sizes only."""
    df = _synthetic("acrima", 300, pos_every=3, pair_every=7)
    a, b = propose_split(df, "acrima", seed=1), propose_split(df, "acrima", seed=2)
    assert a.assignment != b.assignment
    count = lambda r: {k: (p["images"], p["positives"]) for k, p in r.report["partitions"].items()}
    assert count(a) == count(b) and a.score == pytest.approx(b.score)


def test_ineligible_rows_get_no_split_and_deferred_datasets_refuse() -> None:
    df = _synthetic("papila", 60, pos_every=4)
    df.loc[df.index[:5], "binary_eligible"] = "false"
    r = propose_split(df, "papila", seed=2)
    assert not set(df.node_id[:5]) & set(r.assignment)
    with pytest.raises(ValueError, match="deferred"):
        propose_split(df.assign(dataset="origa"), "origa")


def test_overlap_check_ignores_ineligible_members() -> None:
    df = _synthetic("chaksu", 4, pos_every=2)
    df.loc[0, "group_id"] = df.loc[1, "group_id"]
    df["split"] = ["train", "test", "train", "val"]
    assert check_no_group_overlap(df) == [df.loc[0, "group_id"]]
    df.loc[0, ["binary_eligible", "split"]] = ["false", ""]  # e.g. excluded P10_Image1
    assert check_no_group_overlap(df) == []


def test_exact_duplicate_sensitivity_cohort_keeps_smallest_node_id() -> None:
    from src.data.cohorts import exact_duplicate_sensitivity_cohort, exact_duplicate_sets, primary_cohort

    base = dict(scope="within", evidence="e", source_reference="s", reviewer="", review_date="")
    links = _links([dict(node_a="c:1", node_b="c:2", link_type="exact_duplicate", **base),
                    dict(node_a="c:2", node_b="c:3", link_type="exact_duplicate", **base),
                    dict(node_a="c:4", node_b="c:5", link_type="precautionary", **base)])
    nodes = [f"c:{i}" for i in range(1, 7)]
    sets = exact_duplicate_sets(nodes, links)
    assert sets == {"c:1": "c_X001", "c:2": "c_X001", "c:3": "c_X001"}
    df = pd.DataFrame({"node_id": nodes, "dataset": "c", "split": "test", "binary_eligible": "true",
                       "exact_duplicate_set": [sets.get(n, "") for n in nodes]})
    df.loc[df.node_id == "c:1", "binary_eligible"] = "false"  # an excluded member is not representative
    assert primary_cohort(df, "c", "test").node_id.tolist() == ["c:2", "c:3", "c:4", "c:5", "c:6"]
    assert exact_duplicate_sensitivity_cohort(df, "c", "test").node_id.tolist() == ["c:2", "c:4", "c:5", "c:6"]


def test_train_image_linked_to_source_test_is_excluded_in_metadata_only() -> None:
    from src.data.unify import TRAIN_TEST_LINK_REASON, exclude_train_linked_to_test

    rows = []
    for nid, split in (("chaksu:a", "Train"), ("chaksu:b", "Test"), ("chaksu:c", "Train"), ("chaksu:d", "Train")):
        row = {c: "" for c in UNIFIED_COLUMNS}
        row.update(node_id=nid, dataset="chaksu", source_split=split, label="0", binary_eligible="true")
        rows.append(row)
    df = pd.DataFrame(rows)
    base = dict(scope="within", evidence="e", source_reference="s", reviewer="", review_date="")
    links = _links([dict(node_a="chaksu:a", node_b="chaksu:b", link_type="precautionary", **base),
                    dict(node_a="chaksu:c", node_b="chaksu:d", link_type="precautionary", **base)])
    assert exclude_train_linked_to_test(df, links) == ["chaksu:a"]
    assert df.set_index("node_id").binary_eligible.to_dict() == {
        "chaksu:a": "false", "chaksu:b": "true", "chaksu:c": "true", "chaksu:d": "true"}
    assert df.loc[0, "exclusion_reason"] == TRAIN_TEST_LINK_REASON
    assert exclude_train_linked_to_test(df, links) == []  # idempotent
