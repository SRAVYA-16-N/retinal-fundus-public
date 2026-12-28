"""Unified manifest: one row per source image across all six datasets (5,673 rows).

Source fields are copied unchanged from the per-dataset manifests (prefix `source_` or the
original column names listed in SOURCE_COLUMNS); derived fields are computed here and kept
in separate columns:

- `label`: derived binary target, "0" or "1"; **blank** when no approved mapping exists
  (ORIGA, REFUGE2, PAPILA suspects). There is no sentinel class value.
- `label_status`: why `label` is set or blank.
- `binary_eligible` / `exclusion_reason`: eligibility for binary analysis; exclusions are
  metadata only, source files are never touched.
- `patient_id`: verified source identity only (PAPILA); blank elsewhere.
- `group_id` / `group_basis`: dependence component (src.data.links), never a patient ID.
- `exact_duplicate_set`: within-dataset exact-duplicate group (src.data.cohorts), blank otherwise.
- `split`: project partition; blank for ineligible rows and for deferred datasets.
- `split_status`: `candidate_unapproved` for assigned rows until the protocol is approved.

The positive class differs by dataset (see `endpoint`); Chaksu's is expert-majority glaucoma
suspicion, not a confirmed diagnosis.
"""

from __future__ import annotations

import pandas as pd

UNIFIED_COLUMNS = [
    "node_id", "dataset", "image_id", "relative_path", "fov_type", "camera", "eye",
    "source_label", "source_label_column", "source_label_reference",
    "label", "label_status", "endpoint", "binary_eligible", "exclusion_reason",
    "patient_id", "patient_id_source",
    "group_id", "group_basis", "exact_duplicate_set",
    "source_split", "source_split_scheme", "source_split_alt", "source_split_alt_scheme",
    "split", "split_status",
    "od_mask", "oc_mask", "annotation_method",
    "od_contour_exp1", "oc_contour_exp1", "od_contour_exp2", "oc_contour_exp2",
    "file_sha256", "pixel_sha256", "phash", "width", "height",
    "source_manifest", "source_row",
]

FOV = {"full_fundus": "full", "optic_disc_crop": "crop"}
ENDPOINT = {
    "chaksu": "glaucoma suspect (expert majority, image-based)",
    "papila": "clinical glaucoma diagnosis (suspects excluded)",
    "acrima": "glaucoma as labelled by source (filename rule)",
    "rimone_dl": "glaucoma by expert visual re-labelling (RIM-ONE DL)",
    "origa": "unresolved",
    "refuge2": "unresolved",
}

# Rows excluded for dependence reasons. Chaksu project Test must equal source Test, so a
# source-Train image linked (precautionary or stronger, within Chaksu) to a source-Test image
# cannot be assigned anywhere: it is excluded in metadata (`exclude_train_linked_to_test`).
# P10_Image1 is the documented first case (memo v4); the rule is applied generally.
TRAIN_TEST_LINK_REASON = "precautionary_link_to_source_test"
PRECAUTIONARY_EXCLUSIONS = {
    "chaksu:P10_Image1.jpg-P10_Image1-1.jpg": TRAIN_TEST_LINK_REASON,
}


def _blank_row() -> dict:
    return {c: "" for c in UNIFIED_COLUMNS}


def unify_dataset(dataset: str, manifest: pd.DataFrame, manifest_name: str) -> pd.DataFrame:
    rows = []
    for i, r in enumerate(manifest.to_dict("records"), start=2):
        u = _blank_row()
        u.update(dataset=dataset, image_id=r["image_id"], node_id=f"{dataset}:{r['image_id']}",
                 relative_path=r["relative_path"], endpoint=ENDPOINT[dataset],
                 source_manifest=manifest_name, source_row=str(i))
        u["fov_type"] = "full" if dataset == "chaksu" else FOV[r["fov_type"]]
        u["camera"] = r.get("camera", "")
        u["eye"] = r.get("eye", "")
        for k in ("od_mask", "oc_mask", "annotation_method", "od_contour_exp1", "oc_contour_exp1",
                  "od_contour_exp2", "oc_contour_exp2"):
            u[k] = r.get(k, "")

        if dataset == "chaksu":
            u.update(source_label=r["label"], source_label_column=f"{r['source_csv']}:{r['source_label_column']}",
                     source_label_reference="5-expert majority (Kumar et al. 2023; reconciled)",
                     source_split=r["split"], source_split_scheme="chaksu_official")
            u["label"] = {"NORMAL": "0", "GLAUCOMA SUSPECT": "1"}[r["label"]]
            u["label_status"] = "approved_source_mapping"
        elif dataset == "papila":
            u.update(source_label=r["source_label"],
                     source_label_column=f"{r['source_spreadsheet']}:{r['source_sheet']}:row{r['source_row']}:{r['source_label_column']}",
                     source_label_reference=r["label_reference"],
                     patient_id=r["patient_id"], patient_id_source=f"clinical spreadsheet ID {r['source_patient_id']}")
            if r["source_label"] in ("0", "1"):
                u["label"], u["label_status"] = r["source_label"], "approved_source_mapping"
            else:
                u["label_status"], u["exclusion_reason"] = "excluded_class_suspect", r["exclusion_reason"]
        elif dataset == "acrima":
            u.update(source_label=r["source_label"], source_label_column="filename",
                     source_label_reference=r["source_document"])
            u["label"] = "1" if r["label"] == "GLAUCOMA" else "0"
            u["label_status"] = "approved_source_mapping"
        elif dataset == "rimone_dl":
            u.update(source_label=r["source_label"], source_label_column="class folder",
                     source_label_reference="Fumero et al. 2020, doi:10.5566/ias.2346",
                     source_split=r["random_source_split"], source_split_scheme="rimone_random",
                     source_split_alt=r["hospital_source_split"], source_split_alt_scheme="rimone_hospital")
            u["label"] = "1" if r["label"] == "GLAUCOMA" else "0"
            u["label_status"] = "approved_source_mapping"
        elif dataset == "origa":
            u.update(source_label=r["source_label"], source_label_column=f"{r['source_csv']}:{r['source_label_column']}",
                     source_label_reference=r["source_url"], source_split=r["source_split"],
                     source_split_scheme="rddnet_origa", label_status="mapping_unverified",
                     exclusion_reason="label_mapping_unverified")
        elif dataset == "refuge2":
            u.update(source_label=r["source_label"],
                     source_label_column=f"{r['internal_source_csv']}:row{r['internal_source_row']}:{r['source_label_column']}",
                     source_label_reference=r["source_url"],
                     source_split=r["internal_source_split"], source_split_scheme="rddnet_refuge2_internal",
                     source_split_alt=r["external_source_split"], source_split_alt_scheme="rddnet_refuge2_external",
                     label_status=r["label_status"])
            reasons = ["label_mapping_unverified"]
            if r["exclusion_reason"]:
                reasons.insert(0, r["exclusion_reason"])
            u["exclusion_reason"] = ";".join(reasons)
        else:  # pragma: no cover
            raise KeyError(dataset)

        if u["node_id"] in PRECAUTIONARY_EXCLUSIONS:
            u["exclusion_reason"] = ";".join(filter(None, [u["exclusion_reason"], PRECAUTIONARY_EXCLUSIONS[u["node_id"]]]))
        u["binary_eligible"] = "true" if (u["label"] in ("0", "1") and not u["exclusion_reason"]) else "false"
        rows.append(u)
    return pd.DataFrame(rows, columns=UNIFIED_COLUMNS)


def unify(manifests: dict[str, pd.DataFrame], names: dict[str, str]) -> pd.DataFrame:
    order = ["chaksu", "papila", "acrima", "rimone_dl", "origa", "refuge2"]
    df = pd.concat([unify_dataset(d, manifests[d], names[d]) for d in order], ignore_index=True)
    dup = df["node_id"][df["node_id"].duplicated()]
    if len(dup):
        raise ValueError(f"duplicate node_id values: {dup.tolist()[:5]}")
    bad = df[(df.label != "") & ~df.label.isin(["0", "1"])]
    if len(bad):
        raise ValueError("non-binary derived labels present")
    if ((df.binary_eligible == "true") & (df.label == "")).any():
        raise ValueError("eligible row without a derived label")
    return df


def exclude_train_linked_to_test(unified: pd.DataFrame, links: pd.DataFrame) -> list[str]:
    """Mark Chaksu source-Train rows that share a within-dataset link with a source-Test row.

    Applies to every link type (patient/exact/near-duplicate/precautionary). Returns the node_ids
    newly excluded; rows already carrying the reason are left unchanged. Metadata only.
    """
    ch = unified[unified.dataset == "chaksu"].set_index("node_id").source_split
    within = links[(links.scope == "within") & links.node_a.isin(ch.index) & links.node_b.isin(ch.index)]
    targets = set()
    for r in within.itertuples(index=False):
        sa, sb = ch[r.node_a], ch[r.node_b]
        if {sa, sb} == {"Train", "Test"}:
            targets.add(r.node_a if sa == "Train" else r.node_b)
    added = []
    for node in sorted(targets):
        i = unified.index[unified.node_id == node][0]
        reasons = [x for x in unified.at[i, "exclusion_reason"].split(";") if x]
        if TRAIN_TEST_LINK_REASON not in reasons:
            reasons.append(TRAIN_TEST_LINK_REASON)
            added.append(node)
        unified.at[i, "exclusion_reason"] = ";".join(reasons)
        unified.at[i, "binary_eligible"] = "false"
    return added
