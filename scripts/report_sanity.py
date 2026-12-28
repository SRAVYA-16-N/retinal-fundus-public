"""Sanity-run report (reports/sanity_resnet50.md + training-curve figure) from saved artifacts only.

    python scripts/report_sanity.py --run <runs>/baseline_resnet50_chaksu_lr0.0003_s20261101 \
        --integration <integration_report.json> --out reports/sanity_resnet50.md --fig reports/figures/sanity_resnet50_curves.png

Checks recorded: real optimiser updates every epoch and AMP-skipped steps; early-stopping behaviour; the
best checkpoint is the first epoch with maximal validation AUC; the reloaded best checkpoint's validation
predictions are complete (every eligible Chaksu validation image exactly once) and reproduce the recorded
AUC; class behaviour at the validation Youden threshold; epoch time and peak memory; GPU resume evidence
from the integration run. Validation only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import pandas as pd  # noqa: E402

from src import metrics as M  # noqa: E402
from src.data.datasets import read_manifest  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--integration", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", required=True)
    a = ap.parse_args(argv)
    run = Path(a.run)
    h = pd.read_csv(run / "history.csv")
    done = json.loads((run / "COMPLETE.json").read_text())
    cfg = json.loads((run / "config.json").read_text())
    preds = pd.read_parquet(run / "preds_val.parquet")
    m = read_manifest()
    val_ids = set(m[(m.dataset == "chaksu") & (m.binary_eligible == "true") & (m.split == "val")].node_id)
    complete = set(preds.node_id) == val_ids and preds.node_id.is_unique
    auc = M.roc_auc(preds.label, preds.prob)
    thr = M.youden_threshold(preds.label, preds.prob)
    t = M.thresholded(preds.label, preds.prob, thr["threshold"])
    first_max = int(h.val_auc.idxmax())
    checks = {
        "every epoch applied optimiser updates": bool((h.epoch_updates > 0).all()),
        "best epoch == first epoch of maximal val AUC": done["best_epoch"] == int(h.epoch[first_max]),
        "val predictions complete (201 unique eligible Chaksu val images)": bool(complete and len(preds) == len(val_ids)),
        "reloaded best checkpoint reproduces recorded val AUC": abs(auc - done["best_val_auc"]) < 1e-6,
        "predicts both classes at the Youden threshold": 0 < (preds.prob >= thr["threshold"]).sum() < len(preds),
    }
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(h.epoch, h.train_loss, label="train (weighted CE)")
    ax[0].plot(h.epoch, h.val_loss, label="validation (weighted CE)")
    ax[0].set_xlabel("epoch"), ax[0].set_ylabel("loss"), ax[0].legend()
    ax[1].plot(h.epoch, h.val_auc, color="C2")
    ax[1].axvline(done["best_epoch"], ls="--", color="grey", label=f"best epoch {done['best_epoch']}")
    ax[1].set_xlabel("epoch"), ax[1].set_ylabel("validation ROC AUC"), ax[1].legend()
    fig.suptitle(f"{run.name} (Chaksu, validation only)")
    fig.tight_layout()
    Path(a.fig).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.fig, dpi=120)
    resume = {}
    if a.integration:
        resume = json.loads(Path(a.integration).read_text()).get("gpu_resume", {})
    lines = [f"# Sanity run: ResNet-50 on Chaksu (seed {cfg['config']['seed']}, LR {cfg['config']['lr']:g})", "",
             "Validation only; no test data was read. This run is also the ResNet-50 3e-4 cell of the LR grid.", "",
             f"- Run: `{run.name}`; code commit `{cfg['fingerprints']['code']['commit']}`; manifest "
             f"`{cfg['fingerprints']['data']['manifest_sha256_lf'][:12]}…`.",
             f"- Epochs run: {done['epochs_run']} of {cfg['config']['epochs']} (early stop: {done['stopped_early']}); "
             f"best epoch {done['best_epoch']}; best validation AUC {done['best_val_auc']:.4f}.",
             f"- Real optimiser updates: {done['updates']}; AMP-skipped steps: {done['skipped_steps']} "
             f"(per epoch: {h.epoch_skipped_steps.tolist()}).",
             f"- Epoch time {h.seconds.mean():.1f} s (mean; concurrent with another job on the second T4); "
             f"peak allocated memory {h.peak_mem_gib.max():.2f} GiB.",
             f"- Validation at the Youden threshold {thr['threshold']:.4f}: sensitivity {t['sensitivity']:.3f}, "
             f"specificity {t['specificity']:.3f}; confusion {t['confusion']}.", "",
             "## Checks", ""] + [f"- {'PASS' if ok else 'FAIL'}: {k}" for k, ok in checks.items()]
    if resume:
        lines += ["", "## Interruption / resume (GPU integration run)", "",
                  f"- {'PASS' if resume.get('passed') else 'FAIL'}: killed after its first epoch checkpoint, relaunched, "
                  f"resumed from last.pt; epochs {resume.get('epochs')}."]
    import os

    lines += ["", f"![training curves]({Path(os.path.relpath(a.fig, Path(a.out).parent)).as_posix()})"]
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-len(checks) - 4:]))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
