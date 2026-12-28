"""Stage / verify the minimal private checkpoint-input dataset for a later Kaggle session (no upload here).

    python scripts/checkpoint_inputs.py stage --campaign <downloaded campaign dir> --lr-grid reports/lr_grid.json \
        --out <staging dir> --slug <owner>/<dataset-slug> --title "<title>" --source "<provenance text>"
    python scripts/checkpoint_inputs.py stage-runs --runs configs/test_access/checkpoint2.yaml         --run-sources <dir> [<dir> ...] --localizer <dir> --out <staging dir> --slug ... --title ... --source ...
    python scripts/checkpoint_inputs.py verify <dataset dir>

`stage` copies only what later sessions need:
- localizer/: best.pt (inference weights), COMPLETE.json, history.csv, centres_{train,val}.csv,
  eval_{train,val}.csv, val_predictions.csv;
- runs/<run id>/ for each LR-grid run at its validation-chosen LR (the reused seed-1 runs): config.json,
  history.csv, best.pt, preds_val.parquet, COMPLETE.json, train.log. best.pt holds weights only (no
  optimiser state); last.pt is not included.
Each run must verify as complete (artifact hashes) before it is staged. A manifest
(checkpoint_inputs_manifest.json) records every file's SHA-256 and size, the source directory and
provenance; `verify` recomputes them (run first thing in the Kaggle session). No source images are
included. dataset-metadata.json is written with `"isPrivate": true`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

LOCALIZER_FILES = ("best.pt", "COMPLETE.json", "history.csv", "centres_train.csv", "centres_val.csv",
                   "eval_train.csv", "eval_val.csv", "val_predictions.csv")
RUN_FILES = ("config.json", "history.csv", "best.pt", "preds_val.parquet", "COMPLETE.json", "train.log")
MANIFEST = "checkpoint_inputs_manifest.json"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stage(a) -> int:
    import run_matrix as RM

    camp, out = Path(a.campaign), Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; stage into a new directory")
    chosen = json.loads(Path(a.lr_grid).read_text())["chosen"]
    runs = []
    for m, c in chosen.items():
        if c["chosen_lr"] is None:
            raise SystemExit(f"{m}: no chosen LR")
        if RM.completion_status(camp / "runs" / c["run_id"]) != "complete":
            raise SystemExit(f"{c['run_id']}: not a verified completion")
        runs.append(c["run_id"])
    files = [(camp / "localizer" / f, Path("localizer") / f) for f in LOCALIZER_FILES]
    files += [(camp / "runs" / r / f, Path("runs") / r / f) for r in runs for f in RUN_FILES]
    entries = []
    for src, rel in files:
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        digest = sha(dst)
        if digest != sha(src):
            raise SystemExit(f"copy of {src} differs")
        entries.append({"path": rel.as_posix(), "sha256": digest, "bytes": dst.stat().st_size})
    loc_done = json.loads((camp / "localizer" / "COMPLETE.json").read_text())
    if loc_done["best_pt_sha256"] != sha(out / "localizer" / "best.pt"):
        raise SystemExit("localizer best.pt differs from its COMPLETE.json")
    manifest = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "source_dir": str(camp), "provenance": a.source,
                "reused_seed1_runs": runs, "files": entries, "total_bytes": sum(e["bytes"] for e in entries),
                "excluded": "non-selected LR-grid runs, the diverged MambaOut-T 1e-3 run (incl. its last.pt), "
                            "integration runs and logs: preserved in the source directory only"}
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out / "dataset-metadata.json").write_text(json.dumps({"title": a.title, "id": a.slug, "isPrivate": True,
                                                           "licenses": [{"name": "other"}]}, indent=2) + "\n")
    print(f"staged {len(entries)} files, {manifest['total_bytes'] / 2**20:.1f} MiB -> {out}")
    return 0


def stage_runs(a) -> int:
    """Stage an explicit run list (e.g. a frozen test-access selection) plus the localizer."""
    import yaml

    import run_matrix as RM

    out, sources = Path(a.out), [Path(s) for s in a.run_sources]
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; stage into a new directory")
    sel = yaml.safe_load(Path(a.runs).read_text(encoding="utf-8"))
    runs = list(sel["runs"]) + [r for r in sel.get("oracle_runs", []) if r not in sel["runs"]]
    if len(set(runs)) != len(runs):
        raise SystemExit("duplicate run ids in the run list")
    located = {}
    for r in runs:
        hits = [s / r for s in sources if (s / r / "COMPLETE.json").exists()]
        if len(hits) != 1:
            raise SystemExit(f"{r}: found in {len(hits)} source directories (need exactly one)")
        if RM.completion_status(hits[0]) != "complete":
            raise SystemExit(f"{r}: not a verified completion")
        located[r] = hits[0]
    loc = Path(a.localizer)
    files = [(loc / f, Path("localizer") / f) for f in LOCALIZER_FILES]
    files += [(located[r] / f, Path("runs") / r / f) for r in runs for f in RUN_FILES]
    entries = []
    for src, rel in files:
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        digest = sha(dst)
        if digest != sha(src):
            raise SystemExit(f"copy of {src} differs")
        entries.append({"path": rel.as_posix(), "sha256": digest, "bytes": dst.stat().st_size})
    if json.loads((loc / "COMPLETE.json").read_text())["best_pt_sha256"] != sha(out / "localizer" / "best.pt"):
        raise SystemExit("localizer best.pt differs from its COMPLETE.json")
    manifest = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "provenance": a.source, "run_list": str(a.runs),
                "run_sources": {r: str(located[r]) for r in runs}, "runs": runs, "files": entries,
                "total_bytes": sum(e["bytes"] for e in entries),
                "excluded": "runs not in the list (non-selected LR-grid cells incl. the diverged MambaOut-T 1e-3 run, "
                            "A3 grid at 3e-4/1e-3), integration/interrupt-check runs, last.pt, logs of the sessions"}
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out / "dataset-metadata.json").write_text(json.dumps({"title": a.title, "id": a.slug, "isPrivate": True,
                                                           "licenses": [{"name": "other"}]}, indent=2) + "\n")
    print(f"staged {len(runs)} runs, {len(entries)} files, {manifest['total_bytes'] / 2**20:.1f} MiB -> {out}")
    return 0


def verify(root: Path) -> int:
    manifest = json.loads((root / MANIFEST).read_text())
    bad = [e["path"] for e in manifest["files"] if not (root / e["path"]).exists() or sha(root / e["path"]) != e["sha256"]]
    if bad:
        print(f"FAIL: {len(bad)} file(s) missing or changed: {bad[:5]}")
        return 1
    print(f"PASS: {len(manifest['files'])} files match {MANIFEST} ({manifest['total_bytes'] / 2**20:.1f} MiB)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stage")
    s.add_argument("--campaign", required=True)
    s.add_argument("--lr-grid", default=str(REPO / "reports" / "lr_grid.json"))
    s.add_argument("--out", required=True)
    s.add_argument("--slug", required=True)
    s.add_argument("--title", required=True)
    s.add_argument("--source", required=True)
    r = sub.add_parser("stage-runs")
    r.add_argument("--runs", required=True, help="YAML with `runs` (and optional `oracle_runs`)")
    r.add_argument("--run-sources", nargs="+", required=True)
    r.add_argument("--localizer", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--slug", required=True)
    r.add_argument("--title", required=True)
    r.add_argument("--source", required=True)
    v = sub.add_parser("verify")
    v.add_argument("root")
    a = ap.parse_args(argv)
    return {"stage": stage, "stage-runs": stage_runs}[a.cmd](a) if a.cmd != "verify" else verify(Path(a.root))


if __name__ == "__main__":
    sys.exit(main())
