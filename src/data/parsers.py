"""Source parsers: rebuild each per-dataset manifest from the original source files.

Each parser reads the dataset's original images, label files and annotations under its
local source root (see `src.data.paths`) and returns a DataFrame with exactly the columns
of the committed canonical manifest `data/metadata/<key>/<key>_manifest.csv`, so the two
can be compared field by field (`src.data.build_manifest compare`).

Parsers are read-only and strict: an ambiguous or missing source match raises
`SourceError` instead of being skipped. All values are strings ('' = blank), matching the
canonical CSVs.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

ZENODO_URL = "https://zenodo.org/records/12562673"
PAPILA_DIR = "PapilaDB-PAPILA-17f8fa7746adb20275b5b6a0d99dc9dfe3007e9f"
PAPILA_REFERENCE = "https://doi.org/10.1038/s41597-022-01388-1"
CHAKSU_DIR = "Chaksu_Originals_Subset"
CHAKSU_CAMERAS = ("Bosch", "Forus", "Remidio")
CHAKSU_LABELS = ("NORMAL", "GLAUCOMA SUSPECT")


class SourceError(RuntimeError):
    """Source files are missing, ambiguous or inconsistent."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _one(matches: list[Path], what: str) -> Path:
    if len(matches) != 1:
        raise SourceError(f"{what}: expected exactly one match, found {len(matches)}: {matches[:3]}")
    return matches[0]


def normalise_chaksu_label(value: str) -> str:
    """Trim, upper-case, collapse whitespace, fix the source typo SUSUPECT -> SUSPECT."""
    return re.sub(r"\s+", " ", str(value).strip().upper()).replace("SUSUPECT", "SUSPECT")


# --------------------------------------------------------------------------- Chaksu


def parse_chaksu(root: Path) -> pd.DataFrame:
    """`root` is the configured Chaksu root (the parent of Chaksu_Originals_Subset).

    Rows come from `<split>/6.0_Glaucoma_Decision/Glaucoma_Decision_Comparison_<camera>_majority.csv`.
    The decision column is `Majority Decision` when present, else `Glaucoma Decision`
    (Test Forus/Remidio). Each CSV row is matched to an original image in
    `<split>/1.0_Original_Fundus_Images/<camera>/` by the part of `Images` before the first
    hyphen (stem, case-insensitive, any extension). The Bosch CSV lists all 145 Bosch images
    in both splits; only rows whose image exists in that split's folder are used.
    """
    base = root / CHAKSU_DIR
    rows = []
    for split in ("Test", "Train"):
        for camera in CHAKSU_CAMERAS:
            name = f"Glaucoma_Decision_Comparison_{camera}_majority.csv"
            csv = base / split / "6.0_Glaucoma_Decision" / name
            if not csv.is_file():
                raise SourceError(f"missing decision CSV {csv}")
            df = pd.read_csv(csv, encoding="utf-8-sig", dtype=str, keep_default_na=False)
            column = "Majority Decision" if "Majority Decision" in df.columns else "Glaucoma Decision"
            if column not in df.columns:
                raise SourceError(f"{csv.name}: no decision column")
            image_dir = base / split / "1.0_Original_Fundus_Images" / camera
            by_stem: dict[str, list[Path]] = defaultdict(list)
            for p in image_dir.iterdir():
                if p.is_file():
                    by_stem[p.stem.lower()].append(p)
            seen: set[str] = set()
            for image_id, decision in zip(df["Images"], df[column]):
                stem = image_id.split("-")[0].rsplit(".", 1)[0].lower()
                matches = by_stem.get(stem, [])
                if not matches:
                    if camera == "Bosch":
                        continue  # image belongs to the other split
                    raise SourceError(f"{split}/{camera}: no image for {image_id!r}")
                image = _one(matches, f"{split}/{camera} image for {image_id!r}")
                if image_id in seen:
                    continue
                seen.add(image_id)
                label = normalise_chaksu_label(decision)
                if label not in CHAKSU_LABELS:
                    raise SourceError(f"{csv.name}: unexpected decision {decision!r} for {image_id!r}")
                masks = {}
                for anatomy, key in (("Disc", "od_mask"), ("Cup", "oc_mask")):
                    mask_dir = base / split / "5.0_OD_OC_Mean_Median_Majority_STAPLE" / camera / anatomy / "Majority"
                    found = [p for p in mask_dir.iterdir() if p.stem.lower() == image.stem.lower()]
                    masks[key] = _rel(_one(found, f"{anatomy} Majority mask for {image.name}"), root)
                rows.append(
                    {
                        "image_id": image_id,
                        "relative_path": _rel(image, root),
                        "split": split,
                        "camera": camera,
                        "label": label,
                        "source_csv": name,
                        "source_label_column": column,
                        "od_mask": masks["od_mask"],
                        "oc_mask": masks["oc_mask"],
                        "annotation_method": "Majority",
                    }
                )
            used = {r["image_id"] for r in rows if r["split"] == split and r["camera"] == camera}
            n_files = sum(len(v) for v in by_stem.values())
            if len(used) != n_files:
                raise SourceError(f"{split}/{camera}: {n_files} image files but {len(used)} matched CSV rows")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- ACRIMA


def parse_acrima(root: Path) -> pd.DataFrame:
    """Labels from the filename rule in Database/Readme.txt: `_g_` marks glaucoma."""
    image_dir = root / "Database" / "Images"
    readme = root / "Database" / "Readme.txt"
    if not readme.is_file():
        raise SourceError("ACRIMA Database/Readme.txt missing")
    files = sorted((p for p in image_dir.iterdir() if p.suffix.lower() == ".jpg"), key=lambda p: _rel(p, root))
    rows = []
    for p in files:
        glaucoma = "_g_" in p.name
        rows.append(
            {
                "dataset": "ACRIMA",
                "image_id": p.stem,
                "relative_path": _rel(p, root),
                "label": "GLAUCOMA" if glaucoma else "NORMAL",
                "patient_id": "",
                "eye": "",
                "camera": "",
                "fov_type": "optic_disc_crop",
                "od_mask": "",
                "oc_mask": "",
                "split": "",
                "source_label": "_g_" if glaucoma else "no _g_ marker",
                "source_label_rule": "filename pattern documented in source README",
                "source_document": "Database/Readme.txt",
            }
        )
    others = [p.name for p in image_dir.iterdir() if p.suffix.lower() != ".jpg"]
    if others:
        raise SourceError(f"ACRIMA: unexpected non-JPG files {others[:5]}")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- ORIGA


def parse_origa(root: Path) -> pd.DataFrame:
    """RDD-Net ORIGA derivative: labels in ORIGA_train.csv / ORIGA_test.csv (raw 0/1, unverified)."""
    rows = []
    for split in ("train", "test"):
        name = f"ORIGA_{split}.csv"
        df = pd.read_csv(root / name, dtype=str, keep_default_na=False)
        for rel, raw in zip(df["ImageName"], df["glaucoma"]):
            path = root / rel
            if not path.is_file():
                raise SourceError(f"ORIGA: {rel} referenced by {name} not found")
            if not rel.startswith(f"ORIGA/{split}/"):
                raise SourceError(f"ORIGA: {rel} not under ORIGA/{split}/")
            rows.append(
                {
                    "dataset": "ORIGA",
                    "image_id": Path(rel).stem,
                    "relative_path": rel,
                    "label": "",
                    "patient_id": "",
                    "eye": "",
                    "camera": "",
                    "fov_type": "optic_disc_crop",
                    "od_mask": "",
                    "oc_mask": "",
                    "split": "",
                    "source_split": split,
                    "source_label": raw,
                    "source_csv": name,
                    "source_label_column": "glaucoma",
                    "label_status": "mapping_unverified",
                    "source_url": ZENODO_URL,
                    "source_version": "v1",
                    "fov_evidence": "six-image visual sample; crop procedure unknown",
                }
            )
    images = {_rel(p, root) for p in (root / "ORIGA").rglob("*") if p.is_file()}
    referenced = {r["relative_path"] for r in rows}
    if images != referenced:
        raise SourceError(f"ORIGA: unreferenced images {sorted(images - referenced)[:5]}")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- PAPILA


def parse_papila(root: Path) -> pd.DataFrame:
    """Diagnosis codes from ClinicalData/patient_data_{od,os}.xlsx (rows from 4; header rows 1-3).

    Codes per the dataset paper: 0 healthy, 1 glaucoma, 2 suspicious.
    """
    import openpyxl

    base = root / PAPILA_DIR
    names = {"0": "NORMAL", "1": "GLAUCOMA", "2": "SUSPECT"}
    rows = []
    for eye in ("OD", "OS"):
        rel_xlsx = f"{PAPILA_DIR}/ClinicalData/patient_data_{eye.lower()}.xlsx"
        wb = openpyxl.load_workbook(root / rel_xlsx, read_only=True, data_only=True)
        ws = wb["Sheet1"]
        header = [c for c in next(ws.iter_rows(min_row=1, max_row=1, values_only=True))]
        diag_col = header.index("Diagnosis")
        for excel_row, values in enumerate(ws.iter_rows(min_row=4, values_only=True), start=4):
            pid = values[0]
            if pid is None:
                continue
            m = re.fullmatch(r"#(\d{3})", str(pid))
            if not m:
                raise SourceError(f"{rel_xlsx} row {excel_row}: unexpected ID {pid!r}")
            code = str(int(values[diag_col])) if values[diag_col] is not None else ""
            if code not in names:
                raise SourceError(f"{rel_xlsx} row {excel_row}: unexpected diagnosis {values[diag_col]!r}")
            num = m.group(1)
            image_id = f"RET{num}{eye}"
            image = base / "FundusImages" / f"{image_id}.jpg"
            if not image.is_file():
                raise SourceError(f"PAPILA: image {image.name} missing for {pid} {eye}")
            contours = {}
            for anatomy, expert, key in (
                ("disc", 1, "od_contour_exp1"), ("cup", 1, "oc_contour_exp1"),
                ("disc", 2, "od_contour_exp2"), ("cup", 2, "oc_contour_exp2"),
            ):
                c = base / "ExpertsSegmentations" / "Contours" / f"{image_id}_{anatomy}_exp{expert}.txt"
                if not c.is_file():
                    raise SourceError(f"PAPILA: contour {c.name} missing")
                contours[key] = _rel(c, root)
            label = names[code]
            rows.append(
                {
                    "dataset": "PAPILA",
                    "image_id": image_id,
                    "relative_path": _rel(image, root),
                    "label": label,
                    "patient_id": f"PAPILA_{num}",
                    "eye": eye,
                    "camera": "",
                    "fov_type": "full_fundus",
                    "od_mask": "",
                    "oc_mask": "",
                    "split": "",
                    "binary_eligible": "false" if label == "SUSPECT" else "true",
                    "exclusion_reason": "suspect_excluded_from_binary" if label == "SUSPECT" else "",
                    "source_patient_id": str(pid),
                    "source_label": code,
                    "source_spreadsheet": rel_xlsx,
                    "source_sheet": "Sheet1",
                    "source_row": str(excel_row),
                    "source_label_column": "Diagnosis",
                    "label_reference": PAPILA_REFERENCE,
                    **contours,
                }
            )
        wb.close()
    df = pd.DataFrame(rows).sort_values("relative_path", kind="stable").reset_index(drop=True)
    images = {p.name for p in (base / "FundusImages").iterdir() if p.is_file()}
    if images != {Path(r).name for r in df["relative_path"]}:
        raise SourceError("PAPILA: FundusImages and clinical records do not correspond one-to-one")
    return df


# --------------------------------------------------------------------------- REFUGE2

_REFUGE2_INTERNAL = {"train": ("Train.csv", "train_rgb_roi"), "val": ("val.csv", "val_rgb_roi"),
                     "test": ("Test.csv", "test_rgb_roi")}
_REFUGE2_EXTERNAL_CATEGORY = {"refuge2tr": "train_rgb_roi", "refuge2va": "val_rgb_roi", "refuge2te": "test_rgb_roi"}


def parse_refuge2(root: Path) -> pd.DataFrame:
    """RDD-Net REFUGE2 derivative with internal (Train/val/Test.csv) and external
    (Refuge2_train/test.csv) partition files. Exact duplicates are detected by file SHA-256;
    pairs with conflicting raw labels are blocked."""
    data = root / "Refuge2_data"
    rows: dict[str, dict] = {}
    for split, (csv_name, folder) in _REFUGE2_INTERNAL.items():
        rel_csv = f"Refuge2_data/Refuge2_data/{csv_name}"
        df = pd.read_csv(root / rel_csv, dtype=str, keep_default_na=False)
        # The three files name the image column differently (ImgName / FileName / data).
        if list(df.columns[:2])[1] != "glaucoma":
            raise SourceError(f"{rel_csv}: second column is {df.columns[1]!r}, expected 'glaucoma'")
        for i, (name, raw) in enumerate(zip(df.iloc[:, 0], df["glaucoma"]), start=2):
            image = data / folder / name
            if not image.is_file():
                raise SourceError(f"REFUGE2: {folder}/{name} from {csv_name} missing")
            image_id = f"REFUGE2_{folder}__{name}"
            if image_id in rows:
                raise SourceError(f"REFUGE2: {image_id} listed twice in internal CSVs")
            rows[image_id] = {
                "dataset": "REFUGE2", "image_id": image_id, "relative_path": _rel(image, root),
                "label": "", "patient_id": "", "eye": "", "camera": "", "fov_type": "optic_disc_crop",
                "od_mask": "", "oc_mask": "", "split": "", "source_label": raw,
                "label_status": "mapping_unverified", "internal_source_csv": rel_csv,
                "internal_source_row": str(i), "internal_source_split": split,
            }
    for split in ("train", "test"):
        csv_name = f"Refuge2_{split}.csv"
        df = pd.read_csv(root / csv_name, dtype=str, keep_default_na=False)
        for i, (path, raw) in enumerate(zip(df["ImageName"], df["glaucoma"]), start=2):
            parts = path.split("/")
            folder = _REFUGE2_EXTERNAL_CATEGORY.get(parts[1]) if len(parts) == 4 else None
            if folder is None:
                raise SourceError(f"REFUGE2: unexpected external path {path!r}")
            image_id = f"REFUGE2_{folder}__{parts[3]}"
            row = rows.get(image_id)
            if row is None:
                raise SourceError(f"REFUGE2: external {path!r} has no internal entry")
            if "external_source_csv" in row:
                raise SourceError(f"REFUGE2: {image_id} listed twice in external CSVs")
            if row["source_label"] != raw:
                raise SourceError(f"REFUGE2: internal/external raw labels disagree for {image_id}")
            row.update(external_source_csv=csv_name, external_source_row=str(i),
                       external_source_split=split, external_source_path=path)
    missing_ext = [k for k, r in rows.items() if "external_source_csv" not in r]
    if missing_ext:
        raise SourceError(f"REFUGE2: {len(missing_ext)} images missing from external CSVs, e.g. {missing_ext[:3]}")

    for row in rows.values():
        row["file_sha256"] = sha256_file(root / row["relative_path"])
    by_hash: dict[str, list[str]] = defaultdict(list)
    for k in sorted(rows):
        by_hash[rows[k]["file_sha256"]].append(k)
    groups = [ids for ids in by_hash.values() if len(ids) > 1]
    # Groups are numbered in SHA-256 order (reproduces the committed canonical numbering).
    groups.sort(key=lambda ids: rows[ids[0]]["file_sha256"])
    for row in rows.values():
        row.update(duplicate_group="", duplicate_group_size="1", label_conflict="false",
                   external_split_overlap="false", training_status="pending_review", exclusion_reason="")
    for n, ids in enumerate(groups, start=1):
        labels = {rows[i]["source_label"] for i in ids}
        splits = {rows[i]["external_source_split"] for i in ids}
        for i in ids:
            r = rows[i]
            r.update(duplicate_group=f"REFUGE2_DUP_{n:03d}", duplicate_group_size=str(len(ids)),
                     label_conflict=str(len(labels) > 1).lower(),
                     external_split_overlap=str(len(splits) > 1).lower())
            if len(labels) > 1:
                r.update(training_status="blocked_label_conflict",
                         exclusion_reason="identical_images_with_conflicting_labels", label_status="conflicting_source_labels")
    out = []
    for k in sorted(rows):
        r = rows[k]
        r.update(source_label_column="glaucoma", source_url=ZENODO_URL, source_version="v1")
        out.append(r)
    columns = ["dataset", "image_id", "relative_path", "label", "patient_id", "eye", "camera", "fov_type", "od_mask",
               "oc_mask", "split", "source_label", "label_status", "internal_source_csv", "internal_source_row",
               "internal_source_split", "external_source_csv", "external_source_row", "external_source_split",
               "external_source_path", "source_label_column", "file_sha256", "duplicate_group",
               "duplicate_group_size", "label_conflict", "external_split_overlap", "training_status",
               "exclusion_reason", "source_url", "source_version"]
    images = {_rel(p, root) for f in ("train_rgb_roi", "val_rgb_roi", "test_rgb_roi") for p in (data / f).iterdir()}
    if images != {r["relative_path"] for r in out}:
        raise SourceError("REFUGE2: image folders and CSV references do not correspond one-to-one")
    return pd.DataFrame(out)[columns]


# --------------------------------------------------------------------------- RIM-ONE-DL


def parse_rimone_dl(root: Path) -> pd.DataFrame:
    """Labels from the class folders (published expert re-labelling, Fumero et al. 2020).

    One row per image identity; the random-partition copy is the primary path and the
    hospital-partition copy must be byte-identical with the same class."""
    img = root / "RIM-ONE_DL_images"
    seg = root / "RIM-ONE_DL_reference_segmentations"
    random_copies: dict[str, tuple[Path, str, str]] = {}
    hospital_copies: dict[str, tuple[Path, str, str]] = {}
    for scheme, target in (("partitioned_randomly", random_copies), ("partitioned_by_hospital", hospital_copies)):
        for split in ("training_set", "test_set"):
            for cls in ("normal", "glaucoma"):
                for p in (img / scheme / split / cls).iterdir():
                    if p.suffix.lower() != ".png":
                        raise SourceError(f"RIM-ONE-DL: unexpected file {p}")
                    if p.stem in target:
                        raise SourceError(f"RIM-ONE-DL: {p.stem} appears twice in {scheme}")
                    target[p.stem] = (p, split, cls)
    if set(random_copies) != set(hospital_copies):
        raise SourceError("RIM-ONE-DL: partition schemes list different identities")
    rows = []
    for image_id in sorted(random_copies):
        p, r_split, cls = random_copies[image_id]
        hp, h_split, h_cls = hospital_copies[image_id]
        if h_cls != cls:
            raise SourceError(f"RIM-ONE-DL: class differs between schemes for {image_id}")
        digest = sha256_file(p)
        if sha256_file(hp) != digest:
            raise SourceError(f"RIM-ONE-DL: bytes differ between schemes for {image_id}")
        masks = {}
        for anatomy, key in (("Disc", "od_mask"), ("Cup", "oc_mask")):
            m = seg / cls / f"{image_id}-1-{anatomy}-T.png"
            if not m.is_file():
                raise SourceError(f"RIM-ONE-DL: mask {m.name} missing")
            masks[key] = _rel(m, root)
        rows.append(
            {
                "dataset": "RIM-ONE-DL", "image_id": image_id, "relative_path": _rel(p, root),
                "label": cls.upper(), "patient_id": "", "eye": "", "camera": "", "fov_type": "optic_disc_crop",
                "od_mask": masks["od_mask"], "oc_mask": masks["oc_mask"], "split": "", "source_label": cls,
                "source_label_rule": "source class folder", "random_source_split": r_split,
                "hospital_source_split": h_split, "hospital_relative_path": _rel(hp, root), "file_sha256": digest,
                "image_license": "RIM-ONE_DL_images/LICENSE.txt",
                "segmentation_license": "RIM-ONE_DL_reference_segmentations/LICENSE.txt",
                "source_repository": "https://github.com/miag-ull/rim-one-dl",
                "cloud_use_status": "pending_clarification",
            }
        )
    return pd.DataFrame(rows)


PARSERS = {
    "chaksu": parse_chaksu,
    "acrima": parse_acrima,
    "origa": parse_origa,
    "papila": parse_papila,
    "refuge2": parse_refuge2,
    "rimone_dl": parse_rimone_dl,
}
