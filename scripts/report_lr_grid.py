"""Summarise an LR grid from saved run artifacts (validation only) and apply the approved selection rule.

    python scripts/report_lr_grid.py --runs <runs dir> --jobs configs/matrix/c2_lr_grid.txt --out reports/lr_grid.md \
        [--json reports/lr_grid.json]

Rule (reports/checkpoint2_execution_plan.md section 6): per model, choose the learning rate whose best
checkpoint has the highest validation ROC AUC; ties -> the lower learning rate. Only COMPLETE runs whose
artifact hashes verify are eligible. A cell whose latest failure record is exactly the harness's
non-finite-loss abort (`DIVERGED_ERROR`) is reported as "diverged": it has no usable best checkpoint, is not
selectable, and does not block the choice among the completed cells (approved 2026-10-16 for the baseline
grid). Every other failure, including the consecutive-AMP-skip abort, and every incomplete cell blocks a
choice for that model. Test data is never read.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import pandas as pd  # noqa: E402

import run_matrix as RM  # noqa: E402
from src.train import load_config  # noqa: E402


def collect(runs: Path, jobs: Path) -> pd.DataFrame:
    rows = []
    for tokens in RM.parse_jobs(jobs):
        rid = RM.job_run_id(tokens)
        cfg = load_config(Path(tokens[0]), {"seed": int(tokens[1]), "dataset": "chaksu",
                                            "lr": float(tokens[tokens.index("--lr") + 1])})
        d = runs / rid
        row = {"model": cfg["model"], "lr": cfg["lr"], "seed": cfg["seed"], "run_id": rid}
        try:
            status = RM.completion_status(d)
        except RM.StaleCompletion as e:
            status = f"stale: {e}"
        if status == "incomplete" and (reason := divergence(d)):
            status = "diverged"
            row["failure"] = reason
            if (d / "history.csv").exists():
                row["epochs_run"] = len(pd.read_csv(d / "history.csv"))
        row["status"] = status
        if status == "complete":
            done = json.loads((d / "COMPLETE.json").read_text())
            h = pd.read_csv(d / "history.csv")
            row.update(best_val_auc=done["best_val_auc"], best_epoch=done["best_epoch"], epochs_run=done["epochs_run"],
                       stopped_early=done["stopped_early"], updates=done["updates"], skipped_steps=done["skipped_steps"],
                       min_val_loss=float(h.val_loss.min()), mean_epoch_seconds=float(h.seconds.mean()),
                       peak_mem_gib=float(h.peak_mem_gib.max()) if h.peak_mem_gib.notna().any() else None)
        rows.append(row)
    return pd.DataFrame(rows)


DIVERGED_ERROR = "FloatingPointError('non-finite training loss')"  # src/train.py accumulate_group, exactly


def divergence(run_dir: Path) -> str | None:
    """The latest failure record's error if it is exactly the non-finite-loss abort, else None."""
    records = sorted(run_dir.glob("FAILED_*.json"))
    if not records:
        return None
    error = json.loads(records[-1].read_text(encoding="utf-8")).get("error", "")
    return error if error == DIVERGED_ERROR else None


def choose(df: pd.DataFrame) -> dict:
    out = {}
    for model, g in df.groupby("model", sort=False):
        blocking = g[~g.status.isin(["complete", "diverged"])]
        if len(blocking):
            out[model] = {"chosen_lr": None, "reason": "incomplete grid: " + ", ".join(blocking.run_id)}
            continue
        ok = g[g.status == "complete"]
        if ok.empty:
            out[model] = {"chosen_lr": None, "reason": "every cell diverged"}
            continue
        best = ok.sort_values(["best_val_auc", "lr"], ascending=[False, True]).iloc[0]
        reason = "highest best-checkpoint validation AUC (tie -> lower LR)"
        if (g.status == "diverged").any():
            reason += "; diverged, not selectable: " + ", ".join(f"{x:g}" for x in g[g.status == "diverged"].lr)
        out[model] = {"chosen_lr": float(best.lr), "best_val_auc": float(best.best_val_auc), "run_id": best.run_id,
                      "reason": reason}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    df = collect(Path(a.runs), Path(a.jobs))
    chosen = choose(df)
    lines = ["# Learning-rate grid (Chaksu validation only)", "",
             "Selection rule: highest best-checkpoint validation ROC AUC per model; ties -> lower LR. "
             "Tuning seed 20261101. No test data was read. \"diverged\" = the run aborted on a non-finite "
             "training loss; it has no usable checkpoint and is not selectable (approved 2026-10-16).", "",
             "| Model | LR | Status | Best val AUC | Best epoch | Epochs run | Early stop | Updates | AMP-skipped | Min val loss | s/epoch | Peak GiB |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples(index=False):
        def g(k, fmt="{}"):
            v = getattr(r, k, None)
            if v is None or (isinstance(v, float) and pd.isna(v)):
                return "—"
            if fmt == "{}" and isinstance(v, float) and v.is_integer():
                v = int(v)
            return fmt.format(v)
        lines.append(f"| {r.model} | {r.lr:g} | {r.status} | {g('best_val_auc', '{:.4f}')} | {g('best_epoch')} | "
                     f"{g('epochs_run')} | {g('stopped_early')} | {g('updates')} | {g('skipped_steps')} | "
                     f"{g('min_val_loss', '{:.4f}')} | {g('mean_epoch_seconds', '{:.1f}')} | {g('peak_mem_gib', '{:.2f}')} |")
    lines += ["", "## Chosen learning rates", "", "| Model | Chosen LR | Best val AUC | Run | Note |", "|---|---|---|---|---|"]
    for m, c in chosen.items():
        lines.append(f"| {m} | {c['chosen_lr'] if c['chosen_lr'] is not None else 'not chosen'} | "
                     f"{c.get('best_val_auc', '—') if c['chosen_lr'] is None else format(c['best_val_auc'], '.4f')} | "
                     f"{c.get('run_id', '—')} | {c['reason']} |")
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps({"runs": df.to_dict("records"), "chosen": chosen}, indent=2, default=str) + "\n")
    print("\n".join(lines[-(len(chosen) + 1):]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
