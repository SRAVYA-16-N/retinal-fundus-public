"""Evaluation from saved prediction files (CPU), following configs/protocol.yaml.

    python -m src.evaluate --runs-root runs --group A0=run_a,run_b,run_c --group A3=run_d,run_e,run_f \
        --split val --pair A3:A0 --out reports/eval_val.json
    python -m src.evaluate ... --split test --final --selection configs/test_access/checkpoint2.yaml

For every group (one model configuration, several seeds):
- Per-seed: each seed's threshold is Youden's J on its own validation predictions; metrics on the
  evaluated split; summary = mean and SD (ddof=1) across seeds (training-run variability).
- Ensemble: per-image mean probability across the group's seeds (protocol rule); its threshold is
  Youden's J on the ensemble's validation predictions (plus the deployable 90 %-specificity threshold);
  all metrics on the evaluated split.
- CIs: stratified cluster bootstrap of the ensemble AUC (src/stats.py), sampling unit labelled per
  dataset. Paired (`--pair A:B`): delta AUC = AUC(A) - AUC(B) on shared replicates. No p-values.
- Sensitivity: the exact-duplicate representative cohort (src/data/cohorts.py) AUC, reported separately.
- Per-camera: counts and AUC per Chaksu camera, flagged when a camera has < 10 positives.
Reading test predictions requires --final and a frozen selection; the read is logged.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import metrics as M
from src import stats as S
from src.data.cohorts import exact_duplicate_sensitivity_cohort
from src.data.datasets import read_manifest
from src.data.paths import REPO_ROOT


def load_preds(run_dir: Path, split: str, oracle: bool = False) -> pd.DataFrame:
    name = f"preds_{split}{'_oracle' if oracle else ''}.parquet"
    p = run_dir / name
    if not p.exists():
        raise FileNotFoundError(f"{run_dir.name}: {name} missing")
    df = pd.read_parquet(p)
    if df.node_id.duplicated().any():
        raise ValueError(f"{run_dir.name}: duplicate predictions in {name}")
    return df


def ensemble(frames: list[pd.DataFrame]) -> pd.DataFrame:
    ids = [set(f.node_id) for f in frames]
    if any(i != ids[0] for i in ids):
        raise ValueError("seed prediction files cover different images")
    base = frames[0][["node_id", "dataset", "label"]].sort_values("node_id").reset_index(drop=True)
    probs = np.stack([f.set_index("node_id").loc[base.node_id, "prob"].to_numpy() for f in frames])
    labels = [f.set_index("node_id").loc[base.node_id, "label"].to_numpy() for f in frames]
    if any((l != base.label.to_numpy()).any() for l in labels):
        raise ValueError("labels differ between seed prediction files")
    return base.assign(prob=probs.mean(axis=0))


def _finite(xs):
    return [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]


def summarise_seeds(per_seed: list[dict], keys=("roc_auc", "sensitivity", "specificity", "f1", "precision", "accuracy",
                                               "sens_at_90spec_descriptive", "ece_15_equal_mass", "brier", "nll")) -> dict:
    out = {}
    for k in keys:
        v = _finite([m[k] for m in per_seed])
        out[k] = {"mean": float(np.mean(v)) if v else math.nan, "sd": float(np.std(v, ddof=1)) if len(v) > 1 else math.nan,
                  "n_seeds": len(v)}
    return out


def evaluate_group(run_dirs: list[Path], split: str, manifest: pd.DataFrame, oracle: bool = False,
                   bootstrap_B: int = S.DEFAULT_B, eval_files: list[Path] | None = None) -> tuple[dict, pd.DataFrame]:
    """`eval_files` (Checkpoint 3 transfer): per-run prediction files to evaluate instead of preds_<split>.parquet in
    the run directory; thresholds always come from each run's own validation predictions (its training dataset)."""
    per_seed, val_frames, eval_frames = [], [], []
    if eval_files is not None and len(eval_files) != len(run_dirs):
        raise ValueError("one evaluation file per run is required")
    for i, d in enumerate(run_dirs):
        val = load_preds(d, "val")
        if eval_files is not None:
            ev = pd.read_parquet(eval_files[i])
            if ev.node_id.duplicated().any() or (ev.run_id != d.name).any():
                raise ValueError(f"{eval_files[i]}: duplicate rows or predictions of another run")
        else:
            ev = load_preds(d, split, oracle) if split != "val" else val
        thr = M.youden_threshold(val.label, val.prob)
        m = M.all_metrics(ev.label, ev.prob, thr["threshold"], M.spec_threshold(val.label, val.prob)["threshold"])
        per_seed.append({"run": d.name, **m, "threshold_provenance": {**thr, "fitted_on": "this seed's validation predictions"}})
        val_frames.append(val)
        eval_frames.append(ev)
    ens_val = ensemble(val_frames)
    ens = ensemble(eval_frames) if split != "val" else ens_val
    thr = M.youden_threshold(ens_val.label, ens_val.prob)
    spec_thr = M.spec_threshold(ens_val.label, ens_val.prob)
    ens_metrics = M.all_metrics(ens.label, ens.prob, thr["threshold"], spec_thr["threshold"])
    meta = manifest.set_index("node_id")
    ens = ens.assign(group_id=meta.loc[ens.node_id, "group_id"].to_numpy(),
                     camera=meta.loc[ens.node_id, "camera"].to_numpy(),
                     exact_duplicate_set=meta.loc[ens.node_id, "exact_duplicate_set"].to_numpy(),
                     split=split, binary_eligible=meta.loc[ens.node_id, "binary_eligible"].to_numpy())
    ci = S.bootstrap(ens.rename(columns={"prob": "ensemble"}), ["ensemble"], M.roc_auc, B=bootstrap_B)
    datasets = sorted(set(ens.dataset))
    sens = {}
    for d in datasets:
        cohort = exact_duplicate_sensitivity_cohort(ens.assign(dataset=ens.dataset), d, split)
        sub = ens[ens.node_id.isin(cohort.node_id)]
        sens[d] = {"n_primary": int((ens.dataset == d).sum()), "n_sensitivity": int(len(sub)),
                   "roc_auc_sensitivity": M.roc_auc(sub.label, sub.prob)}
    cams = {}
    for cam, sub in ens[ens.camera != ""].groupby("camera"):
        pos = int(sub.label.sum())
        cams[cam] = {"n": int(len(sub)), "positives": pos, "roc_auc": M.roc_auc(sub.label, sub.prob),
                     "small_sample": pos < 10}
    result = {"runs": [d.name for d in run_dirs], "split": split, "oracle_crops": oracle,
              "per_seed": per_seed, "seed_summary": summarise_seeds(per_seed),
              "ensemble": {**ens_metrics, "threshold_provenance": {**thr, "fitted_on": "ensemble validation predictions"},
                           "deployable_90spec_threshold": spec_thr,
                           "roc_auc_ci": ci["ensemble"], "bootstrap_design": ci["_design"],
                           "sampling_unit": {d: S.sampling_unit(d) for d in datasets},
                           "note": "ensemble CI reflects image resampling only, not training-seed variability"},
              "exact_duplicate_sensitivity": sens, "per_camera": cams}
    return result, ens


def paired_delta(ens_a: pd.DataFrame, ens_b: pd.DataFrame, name_a: str, name_b: str, B: int = S.DEFAULT_B) -> dict:
    if list(ens_a.node_id) != list(ens_b.node_id):
        raise ValueError("paired comparison needs identical evaluation cohorts")
    df = ens_a[["node_id", "label", "group_id"]].assign(**{name_a: ens_a.prob.to_numpy(), name_b: ens_b.prob.to_numpy()})
    r = S.bootstrap(df, [name_a, name_b], M.roc_auc, B=B, pairs=[(name_a, name_b)])
    return {"delta_auc": r[f"{name_a} - {name_b}"], "design": r["_design"], "hypothesis_test": "none (deferred by protocol)"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", default=str(REPO_ROOT / "runs"))
    ap.add_argument("--group", action="append", required=True, help="NAME=run_id,run_id,...")
    ap.add_argument("--split", required=True, choices=("val", "test"))
    ap.add_argument("--pair", action="append", default=[], help="A:B (delta AUC A - B)")
    ap.add_argument("--oracle", action="store_true", help="use preds_<split>_oracle.parquet")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--selection", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    root = Path(a.runs_root)
    if a.split == "test":
        from src.predict import TestLockError, append_access_log, load_selection
        from src.train import code_fingerprint, sha256_lf

        if not a.final or not a.selection:
            raise TestLockError("test evaluation requires --final and a frozen --selection")
        load_selection(Path(a.selection))
        append_access_log(root, {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "split": "test", "action": "evaluate",
                                 "selection_sha256": sha256_lf(Path(a.selection)), "groups": a.group,
                                 "commit": code_fingerprint()["commit"], "command": " ".join(sys.argv)})
    manifest = read_manifest()
    groups, ens = {}, {}
    for g in a.group:
        name, runs = g.split("=", 1)
        groups[name], ens[name] = evaluate_group([root / r for r in runs.split(",")], a.split, manifest, a.oracle)
    pairs = {}
    for p in a.pair:
        x, y = p.split(":")
        pairs[f"{x} - {y}"] = paired_delta(ens[x], ens[y], x, y)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"split": a.split, "groups": groups, "pairs": pairs}, indent=2, default=str) + "\n")
    print(f"wrote {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
