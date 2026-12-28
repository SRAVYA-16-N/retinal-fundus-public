"""Checkpoint 2 reports and figures from saved, already-evaluated files (CPU; no model is run).

    python scripts/make_c2_reports.py --eval-runs <dir with preds_*.parquet per run> --session-b <Session B output dir> \
        --localizer-val <campaign-1 localizer dir> --crop-cache <predicted train/val crop cache>

Inputs: reports/eval_test.json, reports/eval_test_oracle*.json (python -m src.evaluate --split test --final, logged),
reports/final_selection_val.json, Session B efficiency.json and localizer_test/eval_test.csv, per-run
preds_test.parquet (ROC curves) and history.csv (training curves). Writes reports/table2_baselines.md,
table3_ablation.md, localizer_hit_rate.md, efficiency.md and reports/figures/*.png.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

NAMES = {"resnet50": "ResNet-50", "vit_s16": "ViT-S/16", "convnext_t": "ConvNeXt-T", "maxvit_t": "MaxViT-T",
         "mambaout_t": "MambaOut-T", "A0": "VMamba-T (A0)", "A1": "A1: VMamba-T, disc crop only",
         "A2": "A2: VMamba-T dual view, concat", "A3": "A3: VMamba-T dual view, gated",
         "C1": "C1: ConvNeXt-T dual view, gated", "C2": "C2: MambaOut-T dual view, gated"}
PRETRAIN = {"vit_s16": "IN-21k -> IN-1k (AugReg)"}
BASELINES = ["resnet50", "vit_s16", "convnext_t", "maxvit_t", "mambaout_t", "A0"]
ABLATIONS = ["A0", "A1", "A2", "A3", "convnext_t", "C1", "mambaout_t", "C2"]


def f3(x) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def row(g: str, v: dict) -> str:
    s, e = v["seed_summary"], v["ensemble"]
    ci, dep = e["roc_auc_ci"], e["deployable_90spec"]
    return (f"| {NAMES[g]} | {PRETRAIN.get(g, 'IN-1k')} | {s['roc_auc']['n_seeds']} | "
            f"{f3(s['roc_auc']['mean'])} ± {f3(s['roc_auc']['sd'])} | {f3(e['roc_auc'])} [{f3(ci['ci_low'])}, {f3(ci['ci_high'])}] | "
            f"{f3(e['sensitivity'])} / {f3(e['specificity'])} | {f3(dep['sensitivity'])} ({f3(dep['specificity'])}) | "
            f"{f3(e['sens_at_90spec_descriptive'])} | {f3(e['f1'])} | {f3(e['ece_15_equal_mass'])} | {f3(e['brier'])} | "
            f"{f3(e['nll'])} | {f3(v['exact_duplicate_sensitivity']['chaksu']['roc_auc_sensitivity'])} |")


HEADER = ["| Model | Pretraining | Seeds | AUC per seed (mean ± SD) | Ensemble AUC [95 % CI] | Sens / spec (Youden, val thr.) | "
          "Sens at val 90 %-spec thr. (achieved spec) | Sens at 90 % spec (descriptive) | F1 | ECE | Brier | NLL | AUC, dup.-excluded cohort |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]


def ensemble_probs(eval_runs: Path, runs: list[str], name: str) -> pd.DataFrame:
    from src.evaluate import ensemble, load_preds

    return ensemble([load_preds(eval_runs / r, "test") for r in runs]).rename(columns={"prob": name})


def roc_points(y, p):
    order = np.argsort(-p)
    y = np.asarray(y)[order]
    tps, fps = np.cumsum(y), np.cumsum(1 - y)
    return np.r_[0, fps / max(fps[-1], 1)], np.r_[0, tps / max(tps[-1], 1)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-runs", required=True)
    ap.add_argument("--session-b", required=True)
    ap.add_argument("--localizer-val", required=True)
    ap.add_argument("--crop-cache", required=True)
    a = ap.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.data.datasets import read_manifest

    ev = json.loads((REPO / "reports/eval_test.json").read_text())
    orc = json.loads((REPO / "reports/eval_test_oracle.json").read_text())["groups"]["A3_s123_oracle"]
    dep = json.loads((REPO / "reports/eval_test_oracle_deployed.json").read_text())["groups"]["A3_s123_predicted"]
    vsel = json.loads((REPO / "reports/final_selection_val.json").read_text())
    fm = yaml.safe_load((REPO / "configs/final_model.yaml").read_text())
    sel = yaml.safe_load((REPO / "configs/test_access/checkpoint2.yaml").read_text())
    G, P = ev["groups"], ev["pairs"]
    e0 = G["A0"]["ensemble"]
    cohort = f"Chaksu test, n = {e0['n']} images ({e0['positives']} glaucoma suspect, {e0['negatives']} normal)"
    common = [f"{cohort}; one locked access (`configs/test_access/checkpoint2.yaml`, logged in `reports/test_access_log.jsonl`).",
              "Thresholds come from validation only: each seed's Youden threshold from its own validation predictions; "
              "the ensemble (mean probability over seeds) uses the Youden and 90 %-specificity thresholds of the "
              "ensemble's validation predictions. CIs: stratified cluster bootstrap over dependence groups "
              "(image-level, clustered by dependence group), 2,000 replicates, seed 20261016; they reflect image "
              "resampling of the fixed ensemble, not training-seed variability (that is the per-seed SD). No p-values.",
              "Duplicate-excluded cohort: one representative per exact-duplicate set (336 -> 335)."]
    # ---------------- Table 2
    t2 = ["# Table 2: baselines (Chaksu test)", "", *common, "",
          f"Final model (fixed on validation before this access, `configs/final_model.yaml`): **{NAMES[fm['selected']]}**, "
          f"5-seed ensemble.", "", *HEADER] + [row(g, G[g]) for g in BASELINES]
    t2 += ["", "Paired difference (ensembles, same bootstrap replicates):", "",
           f"- VMamba-T (A0) − MaxViT-T (best non-state-space baseline by the pre-defined validation rule): ΔAUC "
           f"{f3(P['A0 - maxvit_t']['delta_auc']['estimate'])} [{f3(P['A0 - maxvit_t']['delta_auc']['ci_low'])}, "
           f"{f3(P['A0 - maxvit_t']['delta_auc']['ci_high'])}].",
           "", "Per camera, final model (A0 ensemble; cameras with < 10 positives are flagged and not interpretable):", "",
           "| Camera | Images | Positives | AUC | < 10 positives |", "|---|---|---|---|---|"]
    t2 += [f"| {c} | {v['n']} | {v['positives']} | {f3(v['roc_auc'])} | {'yes' if v['small_sample'] else 'no'} |"
           for c, v in G["A0"]["per_camera"].items()]
    (REPO / "reports/table2_baselines.md").write_text("\n".join(t2) + "\n", encoding="utf-8")
    # ---------------- Table 3
    d = vsel["pairs"]["A3 - A0"]["delta_auc"]
    t3 = ["# Table 3: dual-view ablations (Chaksu test)", "", *common, "",
          "All ablations use A3's validation-chosen LR (1e-4) as the plan specifies; A0/A3 have 5 seeds, the others 3.",
          "", *HEADER] + [row(g, G[g]) for g in ABLATIONS]
    t3 += ["", "## Paired ΔAUC on test (ensembles; descriptive, no p-values)", "", "| Comparison | ΔAUC [95 % CI] |", "|---|---|"]
    for k in ("A3 - A0", "A3 - A2", "A3 - A1", "C1 - convnext_t", "C2 - mambaout_t"):
        x = P[k]["delta_auc"]
        lab = k.replace("convnext_t", "ConvNeXt-T").replace("mambaout_t", "MambaOut-T")
        t3.append(f"| {lab} | {f3(x['estimate'])} [{f3(x['ci_low'])}, {f3(x['ci_high'])}] |")
    t3 += ["", "## Final-model decision (validation only, made before test access)", "",
           f"- Validation: A3 ensemble AUC {f3(vsel['groups']['A3']['ensemble']['roc_auc'])} vs A0 "
           f"{f3(vsel['groups']['A0']['ensemble']['roc_auc'])}; ΔAUC {f3(d['estimate'])} [{f3(d['ci_low'])}, {f3(d['ci_high'])}]. "
           "The approved rule needs the CI lower bound > 0, so **A0 was selected**.",
           f"- Test (reported, not used for any choice): ΔAUC(A3 − A0) {f3(P['A3 - A0']['delta_auc']['estimate'])} "
           f"[{f3(P['A3 - A0']['delta_auc']['ci_low'])}, {f3(P['A3 - A0']['delta_auc']['ci_high'])}].",
           "", "## Oracle-crop diagnostic (A3 seeds 1–3, ground-truth disc crops; never deployed)", "",
           f"- Predicted crops (deployed): ensemble AUC {f3(dep['ensemble']['roc_auc'])}; per seed "
           f"{f3(dep['seed_summary']['roc_auc']['mean'])} ± {f3(dep['seed_summary']['roc_auc']['sd'])}.",
           f"- Ground-truth crops: ensemble AUC {f3(orc['ensemble']['roc_auc'])}; per seed "
           f"{f3(orc['seed_summary']['roc_auc']['mean'])} ± {f3(orc['seed_summary']['roc_auc']['sd'])}.",
           "- Thresholds for both come from the same validation predictions (predicted crops)."]
    (REPO / "reports/table3_ablation.md").write_text("\n".join(t3) + "\n", encoding="utf-8")
    # ---------------- localizer
    m = read_manifest().set_index("node_id")
    lv = pd.read_csv(Path(a.localizer_val) / "eval_val.csv")
    lt = pd.read_csv(Path(a.session_b) / "localizer_test" / "eval_test.csv")
    loc = ["# Optic-disc localizer hit rate", "",
           "ResNet-18 heatmap localizer trained on Chaksu train, selected on Chaksu validation (campaign 1). Hit = predicted "
           "centre inside the ground-truth (majority) disc mask; normalised error = centre distance / equivalent disc "
           "diameter (512 frame). Test computed once under the locked selection.", "",
           "| Split | Images | Hit rate | Mean normalised error | Median | Max | Low confidence (peak < 0.1) |", "|---|---|---|---|---|---|---|"]
    for name, t in (("validation", lv), ("test", lt)):
        loc.append(f"| {name} | {len(t)} | {t.hit.mean():.3f} | {t.normalised_error.mean():.4f} | {t.normalised_error.median():.4f} | "
                   f"{t.normalised_error.max():.4f} | {int(t.low_confidence.sum())} |")
    lt["camera"] = m.loc[lt.node_id, "camera"].to_numpy()
    loc += ["", "Test by camera:", "", "| Camera | Images | Hit rate | Mean normalised error |", "|---|---|---|---|"]
    loc += [f"| {c} | {len(t)} | {t.hit.mean():.3f} | {t.normalised_error.mean():.4f} |" for c, t in lt.groupby("camera")]
    loc += ["", "PAPILA localizer evaluation stays deferred (per-expert rasterisation not approved)."]
    (REPO / "reports/localizer_hit_rate.md").write_text("\n".join(loc) + "\n", encoding="utf-8")
    # ---------------- efficiency
    eff = json.loads((Path(a.session_b) / "efficiency" / "efficiency.json").read_text())
    en = {"vmamba_t": "VMamba-T", "vmamba_t_dual_gate": "A3: VMamba-T dual, gated", "convnext_t_dual_gate": "C1: ConvNeXt-T dual, gated",
          "mambaout_t_dual_gate": "C2: MambaOut-T dual, gated", **{k: NAMES[k] for k in ("resnet50", "convnext_t", "vit_s16", "maxvit_t", "mambaout_t")}}
    ef = ["# Efficiency (one Tesla T4, fp16 autocast, 384 × 384)", "",
          f"Measured in Session B on GPU 0 with nothing else running; torch {eff['torch']}. Model compute only (random "
          "inputs on the GPU; preprocessing and data loading excluded). Inference: 10 warm-up + 50 timed iterations with "
          "torch.cuda.synchronize. Training step: AdamW + GradScaler at the training micro-batch (16; dual-view 8), "
          "5 warm-up + 20 timed steps. Peak = max allocated memory over the timed iterations. Dual-view numbers are per "
          "image pair (2 images per forward). No out-of-memory occurred.", "",
          "| Model | Params (M) | GMACs, batch 1 (lower bound) | Img/s b1 | Img/s b32 | ms/batch b32 | Peak GiB b32 | Train step s (batch) | Train peak GiB | Ops fvcore did not count |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in eff["models"].items():
        mc, b1, b32, ts = v["macs_batch1"], v["inference_b1"], v["inference_b32"], v["train_step"]
        ops = ", ".join(sorted(mc.get("unsupported_ops", {}))) or "—"
        ef.append(f"| {en[k]} | {v['params_m']:.2f} | {mc.get('gmacs', '—')} | {b1.get('images_per_s', b1.get('result'))} | "
                  f"{b32.get('images_per_s', b32.get('result'))} | {b32.get('ms_per_batch', '—')} | {b32.get('peak_alloc_gib', '—')} | "
                  f"{ts.get('s_per_step', ts.get('result'))} ({ts['batch']}) | {ts.get('peak_alloc_gib', '—')} | {ops} |")
    ef += ["", "MACs are lower bounds: fvcore counts one multiply-add as one MAC and skips the listed operators. Large "
           "omissions: ViT-S/16 attention (`scaled_dot_product_attention`) and the VMamba selective-scan kernels "
           "(`CrossScanTritonF` and the CUDA selective scan), so ViT-S/16 and VMamba-T/A3 MACs are notably undercounted. These MAC figures must not be used as exact "
           "cross-architecture compute comparisons; the measured throughput and peak memory above are the primary "
           "efficiency evidence. Exact MAC accounting for the uncounted operators (custom counters for attention and "
           "the selective scan) is deferred."]
    (REPO / "reports/efficiency.md").write_text("\n".join(ef) + "\n", encoding="utf-8")
    # ---------------- figures
    figs = REPO / "reports" / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    er = Path(a.eval_runs)
    for fname, groups, title in (("roc_test_baselines.png", BASELINES, "Baselines"),
                                 ("roc_test_ablations.png", ["A0", "A1", "A2", "A3", "C1", "C2"], "Dual-view ablations")):
        fig, ax = plt.subplots(figsize=(5.2, 5))
        for g in groups:
            e = ensemble_probs(er, sel["groups"][g], "p")
            x, y = roc_points(e.label.to_numpy(), e.p.to_numpy())
            ax.plot(x, y, label=f"{NAMES[g]} (AUC {G[g]['ensemble']['roc_auc']:.3f})", lw=1.4)
        ax.plot([0, 1], [0, 1], ":", color="grey")
        ax.set_xlabel("1 − specificity"), ax.set_ylabel("sensitivity"), ax.legend(fontsize=7, loc="lower right")
        ax.set_title(f"{title}: seed-ensemble ROC, Chaksu test (n = {e0['n']})", fontsize=9)
        fig.tight_layout()
        fig.savefig(figs / fname, dpi=130)
        plt.close(fig)
    fig, axes = plt.subplots(2, 6, figsize=(16, 5.2), sharey="row")
    for i, g in enumerate(BASELINES):
        ax_l, ax_a = axes[0][i], axes[1][i]
        for r in sel["groups"][g]:
            h = pd.read_csv(er / r / "history.csv")
            ax_l.plot(h.epoch, h.val_loss, lw=1)
            ax_a.plot(h.epoch, h.val_auc, lw=1)
        ax_l.set_title(NAMES[g], fontsize=8)
    axes[0][0].set_ylabel("validation loss"), axes[1][0].set_ylabel("validation AUC")
    fig.suptitle("Baselines: validation curves per seed (training data only for fitting; validation for stopping/selection)", fontsize=9)
    fig.tight_layout()
    fig.savefig(figs / "training_curves_baselines_val.png", dpi=110)
    plt.close(fig)
    fig, axes = plt.subplots(2, 5, figsize=(14, 5.2), sharey="row")
    for i, g in enumerate(["A1", "A2", "A3", "C1", "C2"]):
        for r in sel["groups"][g]:
            h = pd.read_csv(er / r / "history.csv")
            axes[0][i].plot(h.epoch, h.val_loss, lw=1)
            axes[1][i].plot(h.epoch, h.val_auc, lw=1)
        axes[0][i].set_title(NAMES[g], fontsize=8)
    axes[0][0].set_ylabel("validation loss"), axes[1][0].set_ylabel("validation AUC")
    fig.suptitle("Ablations: validation curves per seed", fontsize=9)
    fig.tight_layout()
    fig.savefig(figs / "training_curves_ablations_val.png", dpi=110)
    plt.close(fig)
    from src.data.crops import CropCacheReader

    cc = CropCacheReader(a.crop_cache)
    val_ids = [n for n in cc.row_of if m.loc[n, "split"] == "val"]
    pick = [val_ids[i] for i in np.linspace(0, len(val_ids) - 1, 8).astype(int)]
    fig, axes = plt.subplots(1, 8, figsize=(16, 2.3))
    for ax, n in zip(axes, pick):
        img, info = cc.get(n)
        ax.imshow(img), ax.set_axis_off()
        ax.set_title(f"label {m.loc[n, 'label']}, peak {info['peak']:.2f}", fontsize=7)
    fig.suptitle("Predicted optic-disc crops (local view), Chaksu validation examples; side = 2 × 0.1838 × FOV side", fontsize=9)
    fig.tight_layout()
    fig.savefig(figs / "crops_examples_val.png", dpi=110)
    plt.close(fig)
    print("reports written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
