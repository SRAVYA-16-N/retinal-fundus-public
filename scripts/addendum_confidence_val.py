"""Addendum Phase 1 (confidence): uncertainty-score selection and calibration comparison on Chaksu VALIDATION.

    python scripts/addendum_confidence_val.py --runs-root <frozen runs holding preds_val.parquet> [--out reports/addendum]

Reads only the saved validation predictions of the five A0 seeds (preds_val.parquet); no test file is opened.
Also writes, for the paper's Discussion (Part B of the audit): a bootstrap CI of the fitted temperature and the ECE
binning sensitivity, both on validation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", default=str(REPO / "reports" / "addendum"))
    a = ap.parse_args(argv)
    from src.addendum import calibration_cv as CV
    from src.addendum import confidence as C
    from src.calibration import apply_temperature, fit_temperature
    from src.data.datasets import read_manifest
    from src.metrics import brier, ece_equal_mass
    from src.stats import DEFAULT_B, DEFAULT_SEED

    runs = yaml.safe_load((REPO / "configs/test_access/checkpoint2.yaml").read_text())["groups"]["A0"]
    frames = [pd.read_parquet(Path(a.runs_root) / r / "preds_val.parquet").set_index("node_id").sort_index() for r in runs]
    ids = frames[0].index
    assert all((f.index == ids).all() for f in frames), "seed files cover different images"
    assert set(frames[0].dataset) == {"chaksu"}
    seeds = np.stack([f.prob.to_numpy() for f in frames])
    man = read_manifest().set_index("node_id").loc[ids]
    assert set(man.split) == {"val"}, "validation only"
    df = pd.DataFrame({"node_id": ids, "label": frames[0].label.to_numpy().astype(int), "prob": seeds.mean(0),
                       "group_id": man.group_id.to_numpy()})
    y, p = df.label.to_numpy(), df.prob.to_numpy()
    t = yaml.safe_load((REPO / "configs/final_model.yaml").read_text())
    thr = json.loads((REPO / "reports/checkpoint3/metrics.json").read_text())["calibration"]["vmamba_t"]["threshold"]
    out = {"split": "chaksu val", "n": int(len(y)), "positives": int(y.sum()), "threshold": thr,
           "ensemble_members": runs, "bootstrap": {"B": DEFAULT_B, "seed": DEFAULT_SEED}}

    # ---------------------------------------------------------------- uncertainty scores
    scores = {}
    for name in C.SCORES:
        m = C.score_metrics(y, p, seeds, thr, name)

        def f_auroc(idx, name=name):
            return C.auroc(C.errors(y[idx], p[idx], thr), C.uncertainty(name, p[idx], seeds[:, idx], thr))

        def f_daurc(idx, name=name):
            return C.risk_coverage(y[idx], p[idx], thr, C.uncertainty(name, p[idx], seeds[:, idx], thr))["delta_aurc_vs_random"]

        m["misclassification_auroc_ci"] = C.bootstrap_ci(df, f_auroc, DEFAULT_B, DEFAULT_SEED)
        m["delta_aurc_ci"] = C.bootstrap_ci(df, f_daurc, DEFAULT_B, DEFAULT_SEED)
        scores[name] = m
    ranked = sorted(C.SCORES, key=lambda s: (-scores[s]["misclassification_auroc"], scores[s]["aurc"]))
    out["scores"] = scores
    out["selection"] = {"rule": "highest validation misclassification AUROC; ties -> lower AURC", "ranking": ranked,
                        "selected": ranked[0],
                        "note": "max_probability and predictive_entropy are monotone transforms of each other for a "
                                "binary output, so their rankings and metrics are identical"}

    # ---------------------------------------------------------------- calibration comparison (reported only)
    out["calibration_cv"] = CV.cross_validate(y, p)

    # ---------------------------------------------------------------- Part B: temperature CI and ECE binning
    T = fit_temperature(y, p)["temperature"]
    from src.stats import replicate_indices

    Ts = [fit_temperature(y[i], p[i])["temperature"] for i in replicate_indices(df, DEFAULT_B, DEFAULT_SEED)]
    out["temperature"] = {"estimate": T, "ci_low": float(np.percentile(Ts, 2.5)), "ci_high": float(np.percentile(Ts, 97.5)),
                          "replicates": DEFAULT_B, "note": "refitted on each cluster-bootstrap replicate of validation"}
    pc = apply_temperature(p, T)
    out["ece_binning_sensitivity_val"] = {
        f"equal_mass_{b}": {"raw": ece_equal_mass(y, p, b), "temperature_scaled_in_sample": ece_equal_mass(y, pc, b)}
        for b in (5, 10, 15, 20, 25)}

    def ece_width(yy, q, b):
        idx = np.minimum((q * b).astype(int), b - 1)
        return float(sum((idx == k).mean() * abs(yy[idx == k].mean() - q[idx == k].mean()) for k in range(b) if (idx == k).any()))

    for b in (10, 15):
        out["ece_binning_sensitivity_val"][f"equal_width_{b}"] = {"raw": ece_width(y, p, b),
                                                                   "temperature_scaled_in_sample": ece_width(y, pc, b)}
    out["brier_val"] = {"raw": brier(y, p), "temperature_scaled_in_sample": brier(y, pc)}

    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / "confidence_val.json").write_text(json.dumps(out, indent=2, default=float) + "\n")

    # risk-coverage figure (validation)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, col in zip(C.SCORES, ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")):
        cv = scores[name]["curve"]
        ax.step(cv["coverage"], cv["risk"], where="post", color=col, lw=1.6,
                label=f"{name.replace('_', ' ')} (AURC {scores[name]['aurc']:.3f})")
    ax.axhline(scores[ranked[0]]["error_rate"], ls="--", color="#666", lw=1, label="random deferral (expected)")
    ax.set_xlabel("Coverage (share of images kept, most certain first)")
    ax.set_ylabel("Error rate among kept images")
    ax.set_title(f"Risk-coverage — VMamba-T A0 ensemble, Chaksu validation (n = {len(y)})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(od / "risk_coverage_val.png", dpi=160)
    print(json.dumps({"selected": ranked[0], **{s: {"auroc": round(scores[s]["misclassification_auroc"], 3),
                                                   "aurc": round(scores[s]["aurc"], 4)} for s in C.SCORES},
                      "temperature": out["temperature"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
