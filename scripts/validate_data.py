"""End-to-end data-pipeline validation (CPU; identical on the local and Kaggle profiles).

    python scripts/validate_data.py --profile local  --out <dir> [--limit-per-split N]
    python scripts/validate_data.py --profile kaggle --out /kaggle/working/data_validation

Checks, all written to <dir>/validation.json (plus per-image rows in <dir>/items.csv):
1. Environment (Python, numpy, pandas, OpenCV, Pillow versions; platform) and code commit
   (`PROJECT_COMMIT` env var or `git rev-parse HEAD`).
2. Manifest fingerprint: LF-normalised SHA-256 of data/manifest.csv equals `outputs_sha256_lf` in
   data/build_info.json; row/eligibility/split counts and the build invariants.
3. Roots exist for the profile; every image and mask path in the manifest resolves to exactly
   one file (missing or ambiguous paths are listed, not skipped). RIM-ONE-DL on Kaggle must
   resolve through the configured wrapper map.
4. FundusDataset over every eligible row of every split (or the first N per dataset/split with
   --limit-per-split), batched with `collate` (batch size 16): shapes, dtypes, finite values,
   label range, mask layout, FOV status; train split also with augmentation (seeded).
5. Audit-mode iteration over ORIGA/REFUGE2 (labels unresolved: label -1, never eligible).
6. Per-image checksum of the evaluation tensor (float32 bytes, SHA-256) and its mean.
7. `--compare <reference.csv> [--compare-info <reference_info.json>]` (full runs only): the run must
   evaluate exactly the reference's node set with byte-identical tensors and crops; any missing,
   extra, duplicated or differing item fails the run. Build a reference with
   `python scripts/validate_data.py make-reference <items.csv> <out dir>` (see make_reference()).
Exit status 0 only if every check passes. Nothing is written outside --out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.build_manifest import invariants  # noqa: E402
from src.data.datasets import DEFAULT_MANIFEST, FundusDataset, collate  # noqa: E402
from src.data.paths import PathResolutionError, load_data_roots  # noqa: E402


def environment() -> dict:
    import cv2
    import PIL
    import yaml

    commit = os.environ.get("PROJECT_COMMIT", "")
    if not commit:
        try:
            commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                                    check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            commit = "unknown"
    return {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
            "opencv": cv2.__version__, "pillow": PIL.__version__, "pyyaml": yaml.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(), "project_commit": commit,
            "working_tree_note": "commit identifies tracked code only; untracked/modified files are not covered"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_lf(path: Path) -> str:
    """SHA-256 after CRLF -> LF (git autocrlf may change line endings on checkout)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_paths(m: pd.DataFrame, roots) -> dict:
    problems = []
    resolved = 0
    for r in m.itertuples(index=False):
        for col in ("relative_path", "od_mask", "oc_mask"):
            rel = getattr(r, col)
            if not rel:
                continue
            try:
                roots.resolve(r.dataset, rel)
                resolved += 1
            except PathResolutionError as e:
                problems.append({"node_id": r.node_id, "column": col, "error": str(e)[:300]})
    return {"resolved_files": resolved, "problems": problems[:50], "problem_count": len(problems)}


def iterate(ds: FundusDataset, label: str, batch_size: int, rows: list, limit: int | None) -> dict:
    n = len(ds) if limit is None else min(limit, len(ds))
    t0 = time.time()
    seen, problems, fov = 0, [], {}
    for start in range(0, n, batch_size):
        items = [ds[i] for i in range(start, min(n, start + batch_size))]
        b = collate(items)
        k = len(items)
        ok = (b["image"].shape == (k, 3, ds.size, ds.size) and b["image"].dtype == np.float32
              and np.isfinite(b["image"]).all() and b["label"].dtype == np.int64
              and all(b["masks"][x].shape == (k, ds.size, ds.size) for x in ("od", "oc")))
        if ds.audit:
            ok = ok and (b["label"] == -1).all() and not b["label_known"].any()
        else:
            ok = ok and np.isin(b["label"], [0, 1]).all() and b["label_known"].all()
        if not ok:
            problems.append({"batch_start": start, "node_ids": b["node_id"][:3]})
        for it in items:
            fov[it["geometry"]["fov_status"]] = fov.get(it["geometry"]["fov_status"], 0) + 1
            if not ds.train:
                rows.append({"node_id": it["node_id"], "context": label,
                             "tensor_sha256": hashlib.sha256(it["image"].tobytes()).hexdigest(),
                             "tensor_mean": float(it["image"].mean()), "fov_status": it["geometry"]["fov_status"],
                             "crop": "{crop_x0},{crop_y0},{crop_x1},{crop_y1}".format(**it["geometry"]),
                             "od_present": it["mask_present"]["od"], "oc_present": it["mask_present"]["oc"],
                             "od_pixels": int((it["masks"]["od"] > 0).sum()), "label": int(it["label"])})
        seen += k
    return {"items": seen, "selected": len(ds), "seconds": round(time.time() - t0, 1), "fov_status": fov,
            "batch_problems": problems, "passed": not problems and seen == n}


COMPARE_COLUMNS = ("node_id", "tensor_sha256", "tensor_mean", "crop")


def compare(items: pd.DataFrame, other_csv: Path, info_json: Path | None = None,
            manifest_sha256_lf: str | None = None) -> dict:
    """Strict cross-run comparison: identical node sets and byte-identical tensors and crops for every item.

    `passed` is False if any reference node is missing from this run, any evaluated node is absent from the
    reference, any node is duplicated, or any tensor/crop differs. Nothing is dropped or tolerated. With
    `info_json` (written next to a reference by `make_compare_reference`), the reference file hash and the
    manifest fingerprint it was produced from must also match.
    """
    ref = pd.read_csv(other_csv, dtype=str, keep_default_na=False)
    missing_cols = [c for c in COMPARE_COLUMNS if c not in ref.columns]
    out: dict = {"reference": str(other_csv), "reference_sha256_lf": sha256_lf(other_csv),
                 "reference_rows": len(ref), "run_rows": len(items), "missing_reference_columns": missing_cols}
    if missing_cols:
        out["passed"] = False
        return out
    dup_ref = ref.node_id[ref.node_id.duplicated()].tolist()
    dup_run = items.node_id[items.node_id.duplicated()].tolist()
    a, b = items.set_index("node_id"), ref.set_index("node_id")
    missing = sorted(set(b.index) - set(a.index))
    extra = sorted(set(a.index) - set(b.index))
    common = sorted(set(a.index) & set(b.index))
    if dup_ref or dup_run:
        a, b = a[~a.index.duplicated()], b[~b.index.duplicated()]
    t_diff = [n for n in common if a.at[n, "tensor_sha256"] != b.at[n, "tensor_sha256"]]
    c_diff = [n for n in common if a.at[n, "crop"] != b.at[n, "crop"]]
    mean_diff = (a.loc[common, "tensor_mean"].astype(float) - b.loc[common, "tensor_mean"].astype(float)).abs()
    out.update({"common_items": len(common), "missing_from_run": len(missing), "missing_examples": missing[:10],
                "not_in_reference": len(extra), "not_in_reference_examples": extra[:10],
                "duplicate_node_ids": {"reference": dup_ref[:10], "run": dup_run[:10]},
                "identical_tensors": len(common) - len(t_diff), "tensor_mismatch_examples": t_diff[:10],
                "identical_crops": len(common) - len(c_diff), "crop_mismatch_examples": c_diff[:10],
                "max_abs_mean_difference": float(mean_diff.max()) if len(mean_diff) else None})
    ok = not (missing or extra or dup_ref or dup_run or t_diff or c_diff) and len(common) > 0
    if info_json is not None:
        info = json.loads(Path(info_json).read_text(encoding="utf-8"))
        out["reference_info"] = info
        out["reference_hash_matches_info"] = info.get("items_sha256_lf") == out["reference_sha256_lf"]
        out["reference_manifest_matches_run"] = info.get("manifest_sha256_lf") == manifest_sha256_lf
        ok = ok and out["reference_hash_matches_info"] and out["reference_manifest_matches_run"]
    out["passed"] = bool(ok)
    return out


def make_reference(items_csv: Path, out_dir: Path, manifest: Path = DEFAULT_MANIFEST) -> dict:
    """Minimal comparison reference: node_id, tensor SHA-256, tensor mean and crop box only (no labels,
    paths or clinical fields), plus reference_info.json with its LF hash and the manifest fingerprint."""
    items = pd.read_csv(items_csv, dtype=str, keep_default_na=False)
    ref = items[list(COMPARE_COLUMNS)].sort_values("node_id")
    if ref.node_id.duplicated().any():
        raise SystemExit("reference has duplicate node_ids")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "reference_items.csv"
    ref.to_csv(target, index=False, lineterminator="\n")
    info = {"items_sha256_lf": sha256_lf(target), "rows": len(ref), "columns": list(COMPARE_COLUMNS),
            "manifest_sha256_lf": sha256_lf(manifest), "source_items_csv_sha256": sha256(items_csv),
            "environment": environment()}
    with open(out_dir / "reference_info.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(info, indent=2) + "\n")
    return info


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "make-reference":
        info = make_reference(Path(sys.argv[2]), Path(sys.argv[3]))
        print(json.dumps({k: info[k] for k in ("rows", "items_sha256_lf", "manifest_sha256_lf")}))
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", required=True, choices=("local", "kaggle"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--limit-per-split", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--compare", default=None, help="reference items CSV from another run (strict; see compare())")
    ap.add_argument("--compare-info", default=None, help="reference_info.json written with the reference")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"environment": environment(), "profile": args.profile, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    manifest = Path(args.manifest)
    m = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    info_path = manifest.parent / "build_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    report["manifest"] = {"path": str(manifest), "sha256_lf": sha256_lf(manifest),
                          "build_info_sha256": info.get("outputs_sha256_lf", {}).get("manifest.csv", "missing"),
                          "rows": len(m), "eligible": int((m.binary_eligible == "true").sum()),
                          "split_counts": {f"{d}/{s}": int(n) for (d, s), n in
                                           m[m.split != ""].groupby(["dataset", "split"]).size().items()},
                          "invariants": invariants(m)}
    report["manifest"]["fingerprint_matches_build_info"] = (
        report["manifest"]["sha256_lf"] == report["manifest"]["build_info_sha256"])
    roots = load_data_roots(args.profile)
    try:
        roots.check_roots()
        report["roots"] = {"ok": True, "roots": {k: str(v) for k, v in roots.roots.items()}}
    except PathResolutionError as e:
        report["roots"] = {"ok": False, "error": str(e)}
    report["paths"] = check_paths(m, roots) if report["roots"]["ok"] else {"skipped": "roots missing"}
    if args.profile == "kaggle" and report["roots"]["ok"]:
        r = m[m.dataset == "rimone_dl"].iloc[0]
        report["rimone_wrapper"] = {"manifest_path": r.relative_path,
                                    "resolved": str(roots.resolve("rimone_dl", r.relative_path))}
    rows: list = []
    runs = {}
    if report["roots"]["ok"] and report["paths"].get("problem_count") == 0:
        for split in ("train", "val", "test"):
            ds = FundusDataset(m, split=split, roots=roots)
            runs[f"eval/{split}"] = iterate(ds, f"eval/{split}", args.batch_size, rows, args.limit_per_split)
            print(split, runs[f"eval/{split}"], flush=True)
        tr = FundusDataset(m, split="train", train=True, seed=20261015, roots=roots)
        runs["train_augmented"] = iterate(tr, "train_aug", args.batch_size, rows,
                                          args.limit_per_split if args.limit_per_split is not None else 64)
        aud = FundusDataset(m, datasets=["origa", "refuge2"], audit=True, roots=roots)
        runs["audit/origa_refuge2"] = iterate(aud, "audit", args.batch_size, rows, args.limit_per_split)
    report["iteration"] = runs
    items = pd.DataFrame(rows)
    items.to_csv(out / "items.csv", index=False, lineterminator="\n")
    if args.compare:
        if args.limit_per_split is not None:
            raise SystemExit("--compare needs a full run; it cannot be combined with --limit-per-split")
        report["comparison"] = compare(items, Path(args.compare), Path(args.compare_info) if args.compare_info else None,
                                       report["manifest"]["sha256_lf"])
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    passed = (report["manifest"]["fingerprint_matches_build_info"] and report["manifest"]["invariants"]["passed"]
              and report["roots"]["ok"] and report["paths"].get("problem_count") == 0 and runs
              and all(r["passed"] for r in runs.values())
              and (not args.compare or report["comparison"]["passed"]))
    report["passed"] = bool(passed)
    with open(out / "validation.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(report, indent=2, default=str) + "\n")
    print("PASSED" if passed else "FAILED", out / "validation.json")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
