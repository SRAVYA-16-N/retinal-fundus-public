"""Regenerate per-dataset manifests from original sources and compare with canonical files.

    python -m src.data.build_manifest regenerate --out <dir> [--datasets chaksu acrima ...]

Writes `<dir>/<key>_manifest.regenerated.csv` and `<dir>/comparison.json` /
`<dir>/comparison.md`. Canonical files under data/metadata/ are only read. The comparison
reports identity, columns, row order and per-field differences; it exits with status 1 if
any semantic difference (identity or field value) is found. Order-only and byte-format
differences are reported but not counted as semantic differences.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from src.data.parsers import PARSERS
from src.data.paths import REPO_ROOT, load_data_roots

METADATA = REPO_ROOT / "data" / "metadata"


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """Deterministic serialisation: UTF-8, LF line endings, all values as strings."""
    df.astype(str).to_csv(path, index=False, lineterminator="\n", encoding="utf-8")


def canonical_path(dataset: str) -> Path:
    return METADATA / dataset / f"{dataset}_manifest.csv"


def compare(dataset: str, regenerated: pd.DataFrame, regenerated_file: Path) -> dict:
    canon_file = canonical_path(dataset)
    canon = pd.read_csv(canon_file, dtype=str, keep_default_na=False)
    regen = regenerated.astype(str)
    result: dict = {
        "dataset": dataset,
        "canonical": str(canon_file.relative_to(REPO_ROOT)).replace("\\", "/"),
        "canonical_sha256": hashlib.sha256(canon_file.read_bytes()).hexdigest(),
        "regenerated_sha256": hashlib.sha256(regenerated_file.read_bytes()).hexdigest(),
        "rows": [len(canon), len(regen)],
        "columns_equal": list(canon.columns) == list(regen.columns),
        "missing_columns": sorted(set(canon.columns) - set(regen.columns)),
        "extra_columns": sorted(set(regen.columns) - set(canon.columns)),
    }
    result["byte_identical"] = result["canonical_sha256"] == result["regenerated_sha256"]
    # Git stores these files with LF; core.autocrlf=true checks them out with CRLF.
    result["byte_identical_lf_normalised"] = (
        canon_file.read_bytes().replace(b"\r\n", b"\n") == regenerated_file.read_bytes())
    dup_c = canon["image_id"][canon["image_id"].duplicated()].tolist()
    dup_r = regen["image_id"][regen["image_id"].duplicated()].tolist()
    ids_c, ids_r = set(canon["image_id"]), set(regen["image_id"])
    result["duplicate_ids"] = {"canonical": dup_c, "regenerated": dup_r}
    result["ids_only_in_canonical"] = sorted(ids_c - ids_r)[:20]
    result["ids_only_in_regenerated"] = sorted(ids_r - ids_c)[:20]
    result["same_identity_set"] = ids_c == ids_r and not dup_c and not dup_r
    result["same_order"] = canon["image_id"].tolist() == regen["image_id"].tolist()
    field_diffs: dict[str, dict] = {}
    if result["same_identity_set"]:
        a = canon.set_index("image_id")
        b = regen.set_index("image_id").reindex(a.index)
        for col in a.columns:
            if col not in b.columns:
                continue
            diff = a[col] != b[col]
            if diff.any():
                ex = diff[diff].index[:3]
                field_diffs[col] = {"count": int(diff.sum()),
                                    "examples": [[i, a.at[i, col], b.at[i, col]] for i in ex]}
    result["field_differences"] = field_diffs
    if not result["same_order"] and result["same_identity_set"]:
        pos = {k: i for i, k in enumerate(canon["image_id"])}
        moved = [k for i, k in enumerate(regen["image_id"]) if pos[k] != i]
        result["order_moved_rows"] = len(moved)
        result["order_examples"] = moved[:5]
    result["semantic_match"] = (
        result["same_identity_set"] and not result["missing_columns"] and not result["extra_columns"]
        and not field_diffs and result["rows"][0] == result["rows"][1]
    )
    return result


def cmd_regenerate(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    roots = load_data_roots("local")
    results = []
    for dataset in args.datasets:
        df = PARSERS[dataset](roots.root(dataset))
        target = out / f"{dataset}_manifest.regenerated.csv"
        if target.exists() and not args.overwrite:
            raise SystemExit(f"{target} exists; use a new --out directory")
        write_csv(df, target)
        results.append(compare(dataset, df, target))
        r = results[-1]
        # Canonical row order is authoritative: once identities and field values are validated,
        # align the regenerated rows to the canonical order by image_id and compare serialization.
        if r["semantic_match"]:
            canon_ids = pd.read_csv(canonical_path(dataset), dtype=str, keep_default_na=False)["image_id"]
            aligned = df.set_index("image_id", drop=False).loc[canon_ids.tolist()].reset_index(drop=True)
            aligned_file = out / f"{dataset}_manifest.aligned.csv"
            write_csv(aligned, aligned_file)
            r["aligned_byte_identical_lf_normalised"] = (
                canonical_path(dataset).read_bytes().replace(b"\r\n", b"\n") == aligned_file.read_bytes())
        else:
            r["aligned_byte_identical_lf_normalised"] = False
        print(f"{dataset}: rows {r['rows']} | semantic_match={r['semantic_match']} "
              f"field_diffs={ {k: v['count'] for k, v in r['field_differences'].items()} } | "
              f"source-order same_order={r['same_order']} byte_identical_lf={r['byte_identical_lf_normalised']} | "
              f"canonical-order aligned byte_identical_lf={r['aligned_byte_identical_lf_normalised']}")
    (out / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    ok = all(r["semantic_match"] and r["aligned_byte_identical_lf_normalised"] for r in results)
    return 0 if ok else 1


def build_unified(manifest_dir: Path, fingerprints: Path, reviews: Path | None, profile: str = "local",
                  uncertain_policy: str = "report"):
    """Unified manifest (split blank), links and groups from source-validated, canonical-order manifests.

    Link sources consumed (and nothing else): `patient_verified` (PAPILA IDs), `exact_duplicate`
    (fingerprints), `precautionary` (Chaksu P-pairs; plus uncertain near-duplicate reviews only
    when `uncertain_policy == "precautionary"`), `near_duplicate_confirmed` (schema-v2 reviews
    with status `confirmed`).
    """
    from src.data import links as L
    from src.data.cohorts import exact_duplicate_sets
    from src.data.unify import UNIFIED_COLUMNS, unify

    manifests, names = {}, {}
    for d in PARSERS:
        f = manifest_dir / f"{d}_manifest.aligned.csv"  # canonical row order, source-validated content
        manifests[d] = pd.read_csv(f, dtype=str, keep_default_na=False)
        names[d] = f"data/metadata/{d}/{d}_manifest.csv"
    unified = unify(manifests, names)
    fp = pd.read_csv(fingerprints, dtype=str, keep_default_na=False)
    if set(fp.node_id) != set(unified.node_id):
        raise SystemExit("fingerprints and unified manifest list different node_ids")
    fpi = fp.set_index("node_id")
    for col in ("file_sha256", "pixel_sha256", "phash", "width", "height"):
        unified[col] = unified.node_id.map(fpi[col])
    roots = load_data_roots(profile)
    rev = pd.read_csv(reviews, dtype=str, keep_default_na=False) if reviews else None
    links = L.build_links(L.patient_links(unified), L.exact_duplicate_links(fp),
                          L.chaksu_precautionary_links(unified, roots.resolve),
                          L.reviewed_near_duplicate_links(rev, uncertain_policy=uncertain_policy))
    from src.data.unify import PRECAUTIONARY_EXCLUSIONS, exclude_train_linked_to_test

    exclude_train_linked_to_test(unified, links)
    missing = [n for n in PRECAUTIONARY_EXCLUSIONS if unified.loc[unified.node_id == n, "binary_eligible"].ne("false").any()]
    if missing:
        raise SystemExit(f"documented exclusions not reproduced by the link rule: {missing}")
    group_of = L.components(unified.node_id.tolist(), links)
    basis = L.group_basis(group_of, links)
    unified["group_id"] = unified.node_id.map(group_of)
    unified["group_basis"] = unified.group_id.map(basis)
    sets = exact_duplicate_sets(unified.node_id.tolist(), links)
    unified["exact_duplicate_set"] = unified.node_id.map(sets).fillna("")
    return unified[UNIFIED_COLUMNS], links


def assign_splits(unified: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, dict]:
    from src.data.splits import TARGETS, propose_split

    out = unified.copy()
    reports = {}
    for d in TARGETS:
        res = propose_split(unified, d, seed=seed)
        mask = out.node_id.isin(list(res.assignment))
        out.loc[mask, "split"] = out.loc[mask, "node_id"].map(res.assignment)
        reports[d] = res.report
    out.loc[out.split != "", "split_status"] = "candidate_unapproved"
    return out, reports


P10_TRAIN = "chaksu:P10_Image1.jpg-P10_Image1-1.jpg"


def invariants(m: pd.DataFrame, expected_rows: int = 5673) -> dict:
    """Acceptance checks on a split manifest; `passed` is True only if every check holds."""
    from src.data.splits import DEFERRED, check_no_group_overlap

    elig = m.binary_eligible == "true"
    ch = m[m.dataset == "chaksu"]
    counts = {
        "duplicate_node_ids": int(m.node_id.duplicated().sum()),
        "eligible_without_binary_label": int((elig & ~m.label.isin(["0", "1"])).sum()),
        "ineligible_with_split": int((~elig & (m.split != "")).sum()),
        "eligible_without_split": int((elig & (m.split == "")).sum()),
        "deferred_dataset_rows_with_split": int((m.dataset.isin(DEFERRED) & (m.split != "")).sum()),
        "deferred_dataset_rows_eligible": int((m.dataset.isin(DEFERRED) & elig).sum()),
        "chaksu_source_train_in_test": int(((ch.source_split == "Train") & (ch.split == "test")).sum()),
        "chaksu_source_test_not_in_test": int(((ch.source_split == "Test") & elig[ch.index] & (ch.split != "test")).sum()),
        "patient_id_outside_papila": int(((m.dataset != "papila") & (m.patient_id != "")).sum()),
        "papila_suspects_eligible": int(((m.dataset == "papila") & (m.label_status == "excluded_class_suspect") & elig).sum()),
        "split_without_candidate_status": int(((m.split != "") & (m.split_status != "candidate_unapproved")).sum()),
    }
    checks = {"rows": len(m), **counts, "eligible_group_overlap": check_no_group_overlap(m),
              "p10_train_excluded": bool(m.loc[m.node_id == P10_TRAIN, "binary_eligible"].eq("false").all()
                                         and (m.node_id == P10_TRAIN).sum() == 1)}
    checks["passed"] = (len(m) == expected_rows and all(v == 0 for v in counts.values())
                        and not checks["eligible_group_overlap"] and checks["p10_train_excluded"])
    return checks


def _sha(path: Path, lf: bool = False) -> str:
    data = path.read_bytes()
    return hashlib.sha256(data.replace(b"\r\n", b"\n") if lf else data).hexdigest()


def _write_text(path: Path, text: str) -> None:
    """UTF-8 with LF line endings on every platform (output hashes are recorded LF-normalised)."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def cmd_build(args: argparse.Namespace) -> int:
    """Write the candidate unified manifest, links and split report (after all checks pass)."""
    regen = Path(args.regenerated)
    comparison = json.loads((regen / "comparison.json").read_text(encoding="utf-8"))
    if {c["dataset"] for c in comparison} != set(PARSERS) or not all(
            c["semantic_match"] and c["aligned_byte_identical_lf_normalised"] for c in comparison):
        raise SystemExit(f"{regen}: regeneration is not a complete semantic + aligned match; refusing to build")
    out = Path(args.out)
    targets = [out / n for n in ("manifest.csv", "links.csv", "split_report.json", "build_info.json")]
    existing = [t for t in targets if t.exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"refusing to overwrite {existing}; back them up and pass --overwrite")
    unified, links = build_unified(regen, Path(args.fingerprints), Path(args.reviews),
                                   uncertain_policy=args.uncertain_policy)
    manifest, reports = assign_splits(unified, args.seed)
    checks = invariants(manifest)
    print(json.dumps(checks, indent=1))
    if not checks["passed"]:
        raise SystemExit("invariant checks failed; nothing written")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(manifest, out / "manifest.csv")
    write_csv(links, out / "links.csv")
    reports["_checks"] = checks
    _write_text(out / "split_report.json", json.dumps(reports, indent=2, default=str) + "\n")
    code = ["src/data/" + n for n in ("parsers.py", "unify.py", "links.py", "splits.py", "cohorts.py",
                                      "build_manifest.py", "paths.py")]
    info = {
        "status": "candidate_unapproved (pending final review; protocol not frozen)",
        "command": "python -m src.data.build_manifest " + " ".join(sys.argv[1:]) if sys.argv[0].endswith(
            "build_manifest.py") else "",
        "seed": args.seed, "uncertain_policy": args.uncertain_policy,
        "inputs_sha256": {
            "comparison.json": _sha(regen / "comparison.json"),
            **{f"{d}_manifest.aligned.csv": _sha(regen / f"{d}_manifest.aligned.csv") for d in PARSERS},
            **{f"data/metadata/{d}/{d}_manifest.csv (LF)": _sha(canonical_path(d), lf=True) for d in PARSERS},
            "fingerprints": _sha(Path(args.fingerprints)),
            "reviews (LF)": _sha(Path(args.reviews), lf=True),
            "configs/data.yaml (LF)": _sha(REPO_ROOT / "configs/data.yaml", lf=True),
        },
        "code_sha256_lf": {c: _sha(REPO_ROOT / c, lf=True) for c in code},
        "outputs_sha256_lf": {t.name: _sha(t, lf=True) for t in targets[:3]},
        "counts": {"rows": len(manifest), "eligible": int((manifest.binary_eligible == "true").sum()),
                   "links": int(len(links)), "links_by_type": links.link_type.value_counts().sort_index().to_dict()},
    }
    _write_text(out / "build_info.json", json.dumps(info, indent=2) + "\n")
    print("wrote", [str(t) for t in targets])
    return 0


def cmd_review(args: argparse.Namespace) -> int:
    """Write review copies (never the final repository files): unified manifest with blank
    splits, links, and a DRY-RUN split proposal for the eligible datasets."""
    import json as _json

    from src.data.splits import TARGETS, check_no_group_overlap, propose_split

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; use a new directory")
    out.mkdir(parents=True, exist_ok=True)
    unified, links = build_unified(Path(args.manifests), Path(args.fingerprints),
                                   Path(args.reviews) if args.reviews else None,
                                   uncertain_policy=args.uncertain_policy)
    write_csv(unified, out / "unified_manifest.REVIEW.csv")
    write_csv(links, out / "links.REVIEW.csv")
    proposal = unified.copy()
    reports = {}
    for d in TARGETS:
        res = propose_split(unified, d, seed=args.seed)
        proposal.loc[proposal.node_id.isin(list(res.assignment)), "split"] = \
            proposal.node_id.map(res.assignment)
        reports[d] = res.report
        print(d, _json.dumps({k: (v["images"], v.get("positives")) for k, v in res.report["partitions"].items()}),
              "within tolerance:", res.report["all_within_tolerance"])
    overlap = check_no_group_overlap(proposal)
    reports["_checks"] = {"eligible_group_overlap": overlap,
                          "ineligible_rows_with_split": int(((proposal.binary_eligible != "true") & (proposal.split != "")).sum())}
    write_csv(proposal, out / "split_proposal.DRYRUN.csv")
    (out / "split_proposal.DRYRUN.json").write_text(_json.dumps(reports, indent=2, default=str), encoding="utf-8")
    print("eligible group overlap:", overlap, "| ineligible rows with split:", reports["_checks"]["ineligible_rows_with_split"])
    return 0 if not overlap and reports["_checks"]["ineligible_rows_with_split"] == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("review", help="write REVIEW copies of the unified manifest, links and a DRY-RUN split")
    r.add_argument("--manifests", required=True)
    r.add_argument("--fingerprints", required=True)
    r.add_argument("--reviews", default=None, help="schema-v2 near-duplicate review CSV (optional)")
    r.add_argument("--uncertain-policy", choices=("report", "precautionary"), default="report")
    r.add_argument("--out", required=True)
    r.add_argument("--seed", type=int, default=20261015)
    r.set_defaults(func=cmd_review)
    b = sub.add_parser("build", help="write candidate data/manifest.csv, links.csv, split_report.json")
    b.add_argument("--regenerated", required=True, help="regenerate --out directory (all six aligned matches)")
    b.add_argument("--fingerprints", required=True)
    b.add_argument("--reviews", required=True, help="schema-v2 near-duplicate review CSV")
    b.add_argument("--uncertain-policy", choices=("report", "precautionary"), required=True)
    b.add_argument("--seed", type=int, default=20261015)
    b.add_argument("--out", default=str(REPO_ROOT / "data"))
    b.add_argument("--overwrite", action="store_true")
    b.set_defaults(func=cmd_build)
    p = sub.add_parser("regenerate", help="parse sources and compare with canonical manifests")
    p.add_argument("--out", required=True)
    p.add_argument("--datasets", nargs="+", default=list(PARSERS), choices=list(PARSERS))
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_regenerate)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
