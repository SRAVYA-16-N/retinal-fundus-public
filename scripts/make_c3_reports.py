"""Checkpoint 3 reports, tables and figures from saved predictions and XAI outputs (CPU; no model is run).

    python scripts/make_c3_reports.py --final --c2-runs <Checkpoint 2 runs with preds_val/preds_test> \
        --session-c <Session C output dir> --papila-localizer <dir with papila_localizer_eval.csv> \
        --log-root <dir for this evaluation's final_log.txt> [--out reports/checkpoint3] [--bootstrap 2000]

Reads only saved files. Every test-partition read is preceded by one access-log entry per frozen selection
(src.predict.log_test_access; action "evaluate"). Settings: reports/checkpoint3_execution_plan.md §6 (approved D1-D6).
- Zero-shot = the frozen Chaksu-trained 5-seed ensembles (A0 = VMamba-T, comparator MaxViT-T) on external TEST
  partitions with Chaksu-validation thresholds; in-domain = 3-seed ensembles trained on each external dataset with
  their own validation thresholds; drop = zero-shot minus in-domain on identical images (paired cluster bootstrap).
- Calibration: one temperature per ensemble from its training dataset's validation predictions (D2), transferred
  unchanged; threshold mapped through T (decisions and AUC unchanged by construction).
- XAI: per-image values averaged over seeds, cohort means with stratified cluster-bootstrap CIs (patient-level for
  PAPILA); random controls as pre-declared.
No p-values (protocol). Writes markdown reports, metrics.json and figures under --out.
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

from src import calibration as C  # noqa: E402
from src import metrics as M  # noqa: E402
from src import stats as S  # noqa: E402

TARGETS = ["chaksu", "papila", "acrima", "rimone_dl"]
EXTERNAL = TARGETS[1:]
DS = {"chaksu": "Chaksu", "papila": "PAPILA", "acrima": "ACRIMA", "rimone_dl": "RIM-ONE-DL"}
SCOPE = {"chaksu": "full fundus", "papila": "full fundus", "acrima": "optic-disc crop", "rimone_dl": "optic-disc crop"}
ENDPOINT = {"chaksu": "expert-majority glaucoma suspicion", "papila": "clinical glaucoma diagnosis (suspects excluded)",
            "acrima": "source label", "rimone_dl": "expert visual re-labelling"}
FAM = {"vmamba_t": "VMamba-T (A0 configuration)", "maxvit_t": "MaxViT-T (comparator)"}
XAI_MODELS = {"vmamba_t": "VMamba-T (A0)", "maxvit_t": "MaxViT-T", "convnext_t": "ConvNeXt-T", "resnet50": "ResNet-50",
              "vit_s16": "ViT-S/16", "mambaout_t": "MambaOut-T"}
REGIONS = {"chaksu": ["od", "oc"], "rimone_dl": ["od", "oc"], "papila": ["od_exp1", "oc_exp1", "od_exp2", "oc_exp2"]}


def f3(x) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def ci(d: dict) -> str:
    return f"{f3(d['estimate'])} [{f3(d['ci_low'])}, {f3(d['ci_high'])}]"


class Study:
    def __init__(self, a):
        from src.data.datasets import read_manifest

        self.a, self.manifest = a, read_manifest()
        self.c2, self.sc = Path(a.c2_runs), Path(a.session_c)
        self.out = Path(a.out)
        self.figs = self.out / "figures"
        self.figs.mkdir(parents=True, exist_ok=True)
        g2 = yaml.safe_load((REPO / "configs/test_access/checkpoint2.yaml").read_text())["groups"]
        gi = yaml.safe_load((REPO / "configs/test_access/checkpoint3_indomain.yaml").read_text())["groups"]
        self.runs = {"vmamba_t": {"chaksu": g2["A0"]}, "maxvit_t": {"chaksu": g2["maxvit_t"]}}
        for d in EXTERNAL:
            for m in self.runs:
                self.runs[m][d] = gi[f"{m}_{d}"]
        self.results: dict = {}

    def run_dir(self, rid: str) -> Path:
        return self.c2 / rid if "_chaksu_" in rid else self.sc / "runs" / rid

    def eval_file(self, rid: str, target: str) -> Path:
        if "_chaksu_" in rid and target == "chaksu":
            return self.c2 / rid / "preds_test.parquet"
        return self.sc / "c3_preds" / rid / f"preds_test_{target}.parquet"

    def evaluate(self, m: str, train: str, target: str):
        from src.evaluate import evaluate_group

        key = (m, train, target)
        if key not in self.results:
            runs = self.runs[m][train]
            self.results[key] = evaluate_group([self.run_dir(r) for r in runs], "test", self.manifest,
                                               bootstrap_B=self.a.bootstrap,
                                               eval_files=[self.eval_file(r, target) for r in runs])
        return self.results[key]

    def seed_matrix(self, runs: list[str], files: list[Path]) -> tuple[np.ndarray, np.ndarray, list[str]]:
        frames = [pd.read_parquet(f).set_index("node_id").sort_index() for f in files]
        ids = list(frames[0].index)
        if any(list(f.index) != ids for f in frames):
            raise ValueError("seed files cover different images")
        return np.stack([f.prob.to_numpy() for f in frames]), frames[0].label.to_numpy().astype(int), ids


def table_rows(results: list[tuple[str, dict]]) -> list[str]:
    head = ["| Model | Train → test | Seeds | AUC per seed (mean ± SD) | Ensemble AUC [95 % CI] | Sens / spec at val threshold | "
            "Threshold (source) | ECE | Brier | NLL | Sampling unit |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for label, r in results:
        s, e = r["seed_summary"]["roc_auc"], r["ensemble"]
        c = e["roc_auc_ci"]
        unit = ", ".join(sorted(set(e["sampling_unit"].values())))
        rows.append(f"| {label} | {s['n_seeds']} | {f3(s['mean'])} ± {f3(s['sd'])} | {f3(e['roc_auc'])} [{f3(c['ci_low'])}, "
                    f"{f3(c['ci_high'])}] | {f3(e['sensitivity'])} / {f3(e['specificity'])} | {f3(e['threshold'])} | "
                    f"{f3(e['ece_15_equal_mass'])} | {f3(e['brier'])} | {f3(e['nll'])} | {unit} |")
    return head + rows


def external_reports(st: Study, metrics: dict) -> list[str]:
    from src.evaluate import paired_delta

    L = ["# External generalisation (Checkpoint 3)", "",
         "Zero-shot: the frozen Chaksu-trained 5-seed ensembles (A0 = global-only VMamba-T, the final model; MaxViT-T, the "
         "validation-selected comparator) applied unchanged to each external dataset's **test partition** (decision D1), "
         "with the threshold from Chaksu validation (Youden J of the ensemble). In-domain: the same configurations trained "
         "on each external dataset's own train/validation partitions (3 seeds, decision D3), threshold from that dataset's "
         "validation. Drop = zero-shot AUC − in-domain AUC on identical images, paired stratified cluster bootstrap "
         "(2,000 replicates). Ensemble = mean seed probability; CIs reflect image resampling of fixed checkpoints, not "
         "training variability (see the per-seed SD). No p-values.", "",
         "Endpoints differ: Chaksu = " + ENDPOINT["chaksu"] + "; PAPILA = " + ENDPOINT["papila"] + "; ACRIMA = "
         + ENDPOINT["acrima"] + "; RIM-ONE-DL = " + ENDPOINT["rimone_dl"] + ". Full-fundus and crop results are never pooled.",
         ""]
    for title, ds in (("Table 4: full-fundus transfer (PAPILA)", ["papila"]),
                      ("Table 4b: optic-disc crop transfer (ACRIMA, RIM-ONE-DL; field-of-view + domain + endpoint shift)",
                       ["acrima", "rimone_dl"])):
        L += [f"## {title}", ""]
        for d in ds:
            res, drops = [], []
            for m in FAM:
                zr, ze = st.evaluate(m, "chaksu", d)
                ir, ie = st.evaluate(m, d, d)
                res += [(f"{FAM[m]} | Chaksu → {DS[d]} (zero-shot)", zr), (f"{FAM[m]} | {DS[d]} → {DS[d]} (in-domain)", ir)]
                dd = paired_delta(ze, ie, "zero", "indomain", B=st.a.bootstrap)["delta_auc"]
                drops.append(f"- {FAM[m]}: drop (zero-shot − in-domain) ΔAUC = {ci(dd)}.")
                metrics.setdefault("drop", {}).setdefault(m, {})[d] = dd
            n, pos = res[0][1]["ensemble"]["n"], res[0][1]["ensemble"]["positives"]
            L += [f"### {DS[d]} test partition ({SCOPE[d]}; n = {n}, {pos} positive)", "", *table_rows(res), "", *drops, ""]
    L += ["## Table 6: within-dataset results (own test partition, own validation threshold)", "",
          *table_rows([(f"{FAM[m]} | {DS[d]} → {DS[d]}", st.evaluate(m, d, d)[0]) for d in TARGETS for m in FAM]), "",
          "Chaksu rows are the frozen Checkpoint 2 ensembles (5 seeds); other rows 3 seeds.", "",
          "## Transfer matrix (ensemble ROC AUC; rows = training dataset, columns = test partition)", ""]
    for m in FAM:
        mat = pd.DataFrame(index=[DS[t] for t in TARGETS], columns=[DS[t] for t in TARGETS], dtype=float)
        for tr in TARGETS:
            for te in TARGETS:
                mat.loc[DS[tr], DS[te]] = st.evaluate(m, tr, te)[0]["ensemble"]["roc_auc"]
        metrics.setdefault("transfer_matrix", {})[m] = mat.to_dict()
        L += [f"**{FAM[m]}**", "", "| Train \\ test | " + " | ".join(mat.columns) + " |", "|---" * (len(mat.columns) + 1) + "|"]
        L += [f"| {i} | " + " | ".join(f3(v) for v in row) + " |" for i, row in mat.iterrows()]
        L.append("")
    L += ["Thresholds and temperatures never come from a test partition. Interpretation is limited by small external test "
          "partitions (PAPILA 62 images / 13 positive), endpoint differences and, for the crop datasets, the change of field "
          "of view. A negative drop means the zero-shot model is worse than the in-domain model on the same images; the "
          "in-domain models are an internal reference, not an upper bound."]
    ceiling = [f"{FAM[m]} on {DS[d]}" for m in FAM for d in EXTERNAL if st.evaluate(m, d, d)[0]["ensemble"]["roc_auc"] >= 0.99]
    if ceiling:
        L += ["", "Near-ceiling in-domain AUC (≥ 0.99: " + ", ".join(ceiling) + ") is treated with caution: it may reflect "
              "dataset-specific shortcuts (acquisition, cropping or preprocessing differences between classes) or "
              "same-subject images across partitions that the non-exhaustive near-duplicate search did not detect, and it "
              "inflates the corresponding zero-shot drop."]
    _transfer_figure(st, metrics)
    _roc_external_figure(st)
    for m in FAM:
        for tr in TARGETS:
            for te in TARGETS:
                r = st.evaluate(m, tr, te)[0]
                metrics.setdefault("evaluations", {}).setdefault(m, {}).setdefault(tr, {})[te] = {
                    "seed_summary": r["seed_summary"], "ensemble": {k: v for k, v in r["ensemble"].items()},
                    "exact_duplicate_sensitivity": r["exact_duplicate_sensitivity"], "per_camera": r["per_camera"],
                    "runs": r["runs"]}
    return L


def _transfer_figure(st, metrics):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, m in zip(axes, FAM):
        mat = pd.DataFrame(metrics["transfer_matrix"][m]).T.loc[[DS[t] for t in TARGETS], [DS[t] for t in TARGETS]]
        im = ax.imshow(mat.to_numpy(float), vmin=0.5, vmax=1.0, cmap="viridis")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{mat.iat[i, j]:.3f}", ha="center", va="center", color="w" if mat.iat[i, j] < 0.8 else "k", fontsize=8)
        ax.set_xticks(range(4), mat.columns, rotation=30), ax.set_yticks(range(4), mat.index)
        ax.set_xlabel("test partition"), ax.set_ylabel("trained on"), ax.set_title(FAM[m], fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.8, label="ensemble ROC AUC")
    fig.suptitle("Transfer matrix (diagonal = in-domain; Chaksu row = frozen 5-seed ensembles; others 3 seeds)", fontsize=9)
    fig.savefig(st.figs / "transfer_matrix.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def _roc_points(y, p):
    order = np.argsort(-p, kind="mergesort")
    y = np.asarray(y)[order]
    tps, fps = np.cumsum(y), np.cumsum(1 - y)
    return np.r_[0, fps / max(fps[-1], 1)], np.r_[0, tps / max(tps[-1], 1)]


def _roc_external_figure(st):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for ax, d in zip(axes, EXTERNAL):
        for m, ls in (("vmamba_t", "-"), ("maxvit_t", "--")):
            for tr, col in (("chaksu", "C0"), (d, "C1")):
                r, e = st.evaluate(m, tr, d)
                x, y = _roc_points(e.label.to_numpy(), e.prob.to_numpy())
                ax.plot(x, y, ls, color=col if m == "vmamba_t" else ("C2" if tr == "chaksu" else "C3"), lw=1.3,
                        label=f"{FAM[m].split(' (')[0]}, {'zero-shot' if tr == 'chaksu' else 'in-domain'} "
                              f"({r['ensemble']['roc_auc']:.3f})")
        ax.plot([0, 1], [0, 1], ":", color="grey")
        ax.set_title(f"{DS[d]} test ({SCOPE[d]}, n = {len(e)})", fontsize=9)
        ax.set_xlabel("1 − specificity"), ax.set_ylabel("sensitivity"), ax.legend(fontsize=6.5, loc="lower right")
    fig.suptitle("External test partitions: seed-ensemble ROC curves (zero-shot vs in-domain)", fontsize=9)
    fig.tight_layout()
    fig.savefig(st.figs / "roc_external.png", dpi=130)
    plt.close(fig)


def calibration_reports(st: Study, metrics: dict) -> list[str]:
    import matplotlib.pyplot as plt

    L = ["# Calibration and confidence (Checkpoint 3)", "",
         "Policy D2: the seed probabilities are averaged first; one temperature T per ensemble is then fitted on the "
         "ensemble's validation predictions of its training dataset by minimising NLL of sigmoid(logit(p)/T), T in "
         "[0.05, 20]. The validation threshold t (Youden J) maps to sigmoid(logit(t)/T), so AUC, sensitivity, "
         "specificity and every decision are unchanged by construction; only probability values change. For the "
         "Chaksu-trained models T and t transfer unchanged to the external tests. ECE: 15 equal-mass bins. Risk-coverage: "
         "confidence = |logit(p) − logit(t)|, ties accepted together; because calibration rescales that distance by 1/T, "
         "the referral order and AURC are identical before and after calibration. Differences (calibrated − uncalibrated) "
         "have paired stratified cluster-bootstrap 95 % CIs. Confidence is a model score, not a clinical guarantee.", ""]
    fig_r, axr = plt.subplots(2, 4, figsize=(15, 7))
    fig_c, axc = plt.subplots(1, 4, figsize=(15, 3.8))
    for mi, m in enumerate(FAM):
        runs = st.runs[m]["chaksu"]
        seeds_val, y_val, _ = st.seed_matrix(runs, [st.run_dir(r) / "preds_val.parquet" for r in runs])
        res0 = st.evaluate(m, "chaksu", "chaksu")[0]
        thr = res0["ensemble"]["threshold_provenance"]["threshold"]
        targets = {}
        for d in TARGETS:
            sm, y, ids = st.seed_matrix(runs, [st.eval_file(r, d) for r in runs])
            targets[d] = (sm, y, ids)
        out = C.calibrate_and_transfer(y_val, seeds_val, thr, {d: v[0] for d, v in targets.items()})
        T, tc = out["fit"]["temperature"], out["threshold_calibrated"]
        metrics.setdefault("calibration", {})[m] = {"fit": out["fit"], "threshold": thr, "threshold_calibrated": tc, "targets": {}}
        L += [f"## {FAM[m]} (trained on Chaksu; T = {T:.4f} from Chaksu validation, n = {out['fit']['n']}; "
              f"threshold {thr:.4f} → {tc:.4f})", "",
              "| Test partition | AUC | ECE uncal → cal (Δ [95 % CI]) | Brier uncal → cal (Δ [95 % CI]) | NLL uncal → cal | "
              "AURC | Risk at 80 % / 90 % coverage | Sens / spec (unchanged) |", "|---|---|---|---|---|---|---|---|"]
        meta = st.manifest.set_index("node_id")
        for di, d in enumerate(TARGETS):
            sm, y, ids = targets[d]
            pu, pc = out["targets"][d]["uncalibrated"], out["targets"][d]["calibrated"]
            df = pd.DataFrame({"node_id": ids, "label": y, "group_id": meta.loc[ids, "group_id"].to_numpy(), "unc": pu, "cal": pc})
            be = S.bootstrap(df, ["cal", "unc"], M.ece_equal_mass, B=st.a.bootstrap, pairs=[("cal", "unc")])["cal - unc"]
            bb = S.bootstrap(df, ["cal", "unc"], M.brier, B=st.a.bootstrap, pairs=[("cal", "unc")])["cal - unc"]
            ru, rc = C.risk_coverage(y, pu, thr), C.risk_coverage(y, pc, tc)
            assert abs(ru["aurc"] - rc["aurc"]) < 1e-12 and M.thresholded(y, pu, thr)["confusion"] == M.thresholded(y, pc, tc)["confusion"]
            t = M.thresholded(y, pu, thr)
            rec = {"auc": M.roc_auc(y, pu), "ece_uncal": M.ece_equal_mass(y, pu), "ece_cal": M.ece_equal_mass(y, pc),
                   "ece_delta": be, "brier_uncal": M.brier(y, pu), "brier_cal": M.brier(y, pc), "brier_delta": bb,
                   "nll_uncal": M.nll(y, pu), "nll_cal": M.nll(y, pc), "aurc": ru["aurc"], "risk_at": ru["risk_at"],
                   "sensitivity": t["sensitivity"], "specificity": t["specificity"], "n": len(y), "positives": int(y.sum()),
                   "reliability_uncal": C.reliability_bins(y, pu), "reliability_cal": C.reliability_bins(y, pc)}
            metrics["calibration"][m]["targets"][d] = rec
            L.append(f"| {DS[d]} ({'in-domain' if d == 'chaksu' else 'zero-shot'}) | {f3(rec['auc'])} | {f3(rec['ece_uncal'])} → "
                     f"{f3(rec['ece_cal'])} ({ci(be)}) | {f3(rec['brier_uncal'])} → {f3(rec['brier_cal'])} ({ci(bb)}) | "
                     f"{f3(rec['nll_uncal'])} → {f3(rec['nll_cal'])} | {f3(rec['aurc'])} | {f3(ru['risk_at'][0]['risk'])} / "
                     f"{f3(ru['risk_at'][1]['risk'])} | {f3(t['sensitivity'])} / {f3(t['specificity'])} |")
            ax = axr[mi][di]
            for bins, lab, mk in ((rec["reliability_uncal"], "uncalibrated", "o"), (rec["reliability_cal"], "calibrated", "s")):
                ax.plot([b["mean_prob"] for b in bins], [b["frac_pos"] for b in bins], mk + "-", ms=3, lw=1, label=lab)
            ax.plot([0, 1], [0, 1], ":", color="grey")
            ax.set_title(f"{FAM[m].split(' (')[0]}: {DS[d]} test", fontsize=8)
            ax.set_xlabel("mean predicted probability (15 equal-mass bins)", fontsize=7), ax.set_ylabel("observed fraction positive", fontsize=7)
            ax.legend(fontsize=6)
            if m == "vmamba_t":
                axc[di].step(ru["coverage"], ru["risk"], where="post", lw=1.3, label=f"A0 (AURC {ru['aurc']:.3f})")
            else:
                axc[di].step(ru["coverage"], ru["risk"], where="post", lw=1.3, ls="--", label=f"MaxViT-T (AURC {ru['aurc']:.3f})")
            axc[di].set_title(f"{DS[d]} test", fontsize=8), axc[di].set_xlabel("coverage"), axc[di].set_ylabel("risk (error rate)")
            axc[di].legend(fontsize=6)
        L.append("")
    fig_r.suptitle("Reliability (Chaksu-trained ensembles; temperature and threshold from Chaksu validation)", fontsize=9)
    fig_r.tight_layout(), fig_r.savefig(st.figs / "reliability.png", dpi=120)
    fig_c.suptitle("Risk–coverage (least-confident cases referred first; frozen Chaksu threshold)", fontsize=9)
    fig_c.tight_layout(), fig_c.savefig(st.figs / "risk_coverage.png", dpi=120)
    plt.close("all")
    L += ["## In-domain models (own validation temperature, own test partition)", "",
          "| Model | Dataset | T | ECE uncal → cal | Brier uncal → cal | NLL uncal → cal |", "|---|---|---|---|---|---|"]
    for m in FAM:
        for d in EXTERNAL:
            runs = st.runs[m][d]
            sv, yv, _ = st.seed_matrix(runs, [st.run_dir(r) / "preds_val.parquet" for r in runs])
            thr = st.evaluate(m, d, d)[0]["ensemble"]["threshold_provenance"]["threshold"]
            sm, y, _ = st.seed_matrix(runs, [st.eval_file(r, d) for r in runs])
            o = C.calibrate_and_transfer(yv, sv, thr, {"own": sm})
            pu, pc = o["targets"]["own"]["uncalibrated"], o["targets"]["own"]["calibrated"]
            metrics.setdefault("calibration_indomain", {}).setdefault(m, {})[d] = {
                "temperature": o["fit"]["temperature"], "ece": [M.ece_equal_mass(y, pu), M.ece_equal_mass(y, pc)],
                "brier": [M.brier(y, pu), M.brier(y, pc)], "nll": [M.nll(y, pu), M.nll(y, pc)]}
            L.append(f"| {FAM[m]} | {DS[d]} | {o['fit']['temperature']:.3f} | {f3(M.ece_equal_mass(y, pu))} → {f3(M.ece_equal_mass(y, pc))} | "
                     f"{f3(M.brier(y, pu))} → {f3(M.brier(y, pc))} | {f3(M.nll(y, pu))} → {f3(M.nll(y, pc))} |")
    L += ["", "Calibration is not assumed to help everywhere: transfer of a Chaksu temperature to other datasets can worsen "
          "ECE or Brier, and small partitions give wide intervals.",
          "", "ECE is a binned, non-smooth and upward-biased statistic (it is positive even for a perfectly calibrated model "
          "on a finite sample), so its bootstrap distribution can be shifted and the percentile interval of an ECE "
          "difference can fail to contain the point estimate, especially on small partitions. ECE intervals are therefore "
          "descriptive; Brier and NLL differences are the more stable comparisons."]
    return L


def boot_mean(df: pd.DataFrame, cols: list[str], B: int, diff: tuple[str, str] | None = None) -> dict:
    """Cohort mean of per-image values with a stratified cluster-bootstrap percentile CI (shared replicates)."""
    vals = {c: df[c].to_numpy(float) for c in cols}
    point = {c: float(np.nanmean(v)) for c, v in vals.items()}
    reps = {c: [] for c in cols}
    dreps = []
    for idx in S.replicate_indices(df, B):
        for c in cols:
            reps[c].append(np.nanmean(vals[c][idx]))
        if diff:
            dreps.append(np.nanmean(vals[diff[0]][idx]) - np.nanmean(vals[diff[1]][idx]))
    out = {c: {"estimate": point[c], "ci_low": float(np.percentile(reps[c], 2.5)), "ci_high": float(np.percentile(reps[c], 97.5))}
           for c in cols}
    if diff:
        out["difference"] = {"estimate": point[diff[0]] - point[diff[1]], "ci_low": float(np.percentile(dreps, 2.5)),
                             "ci_high": float(np.percentile(dreps, 97.5))}
    return out


def xai_reports(st: Study, metrics: dict) -> list[str]:
    x = pd.concat([pd.read_csv(f) for f in sorted((st.sc / "xai").glob("xai_metrics_*.csv"))], ignore_index=True)
    meta = st.manifest.set_index("node_id")
    x["group_id"] = meta.loc[x.node_id, "group_id"].to_numpy()
    L = ["# Explainability evaluation (Checkpoint 3; post-hoc Grad-CAM, not intrinsic explainability)", "",
         "Grad-CAM of the glaucoma logit at each model's last spatial stage, positive part, bilinear upsampling to the "
         "384 × 384 input; anatomy masks carried through the same geometry (Chaksu and RIM-ONE-DL reference masks; PAPILA "
         "each expert separately, decision D4). Per image the value is averaged over the model's seeds; cohort means have "
         "stratified cluster-bootstrap 95 % CIs (PAPILA patient-level, otherwise image-level clustered by dependence group). "
         "Random-point pointing baseline = the region's area fraction. Saliency alignment with the optic disc is an "
         f"anatomical association, not evidence of clinical reasoning. Map checks: {int(x.map_finite.sum())}/{len(x)} finite, "
         f"{int(x.map_nonconstant.sum())}/{len(x)} non-constant.", "",
         "Target layers (execution plan §6): ResNet-50 `layer4`; ConvNeXt-T, MaxViT-T and MambaOut-T the last stage (their "
         "heads pool before normalising); ViT-S/16 the tokens entering the last block's attention; VMamba-T the last stage "
         "(`layers[-1]`). **Limitation, found after the results:** VMamba's classifier applies a per-position LayerNorm2d "
         "before average pooling, so its pre-declared target is not literally the last spatial map before pooling, unlike "
         "the other backbones. The pre-declared target is kept; Grad-CAM at the normalised map "
         "(`classifier.norm`) could differ, and any such analysis would be post hoc and could not change the title "
         "decision. The low optic-disc enrichment of A0 on full-fundus images is a property of this specific post-hoc "
         "method and target, not a demonstration of where the model's evidence lies.", "",
         "## Table 7: anatomical saliency metrics (test partitions)", "",
         "| Model | Dataset | Region | Images | Mass ratio | Area ratio | Enrichment | Pointing hit | Hit − random baseline [95 % CI] |",
         "|---|---|---|---|---|---|---|---|---|"]
    for m in XAI_MODELS:
        for d in REGIONS:
            sub = x[(x.model == m) & (x.dataset == d)]
            if sub.empty:
                continue
            for reg in REGIONS[d]:
                cols = [f"{reg}_{k}" for k in ("mass_ratio", "area_ratio", "enrichment", "pointing_hit")]
                g = sub.groupby("node_id").agg({**{c: "mean" for c in cols}, "label": "first", "group_id": "first"}).reset_index()
                g[cols[3]] = g[cols[3]].astype(float)
                b = boot_mean(g, cols, st.a.bootstrap, diff=(cols[3], cols[1]))
                metrics.setdefault("xai", {}).setdefault(m, {}).setdefault(d, {})[reg] = {"n": len(g), **b}
                L.append(f"| {XAI_MODELS[m]} | {DS[d]} | {reg} | {len(g)} | {ci(b[cols[0]])} | {f3(b[cols[1]]['estimate'])} | "
                         f"{ci(b[cols[2]])} | {f3(b[cols[3]]['estimate'])} | {ci(b['difference'])} |")
    L += ["", "Exploratory, by reference label (seed-averaged per image, then the mean over images; no intervals): optic-disc "
          "enrichment / pointing hit rate.", "", "| Model | Dataset | Region | Label 0 | Label 1 |", "|---|---|---|---|---|"]
    for m in XAI_MODELS:
        for d in REGIONS:
            sub = x[(x.model == m) & (x.dataset == d)]
            if sub.empty:
                continue
            reg = REGIONS[d][0]
            g = sub.groupby("node_id").agg({f"{reg}_enrichment": "mean", f"{reg}_pointing_hit": "mean", "label": "first"})
            cell = {k: f"{f3(v[f'{reg}_enrichment'].mean())} / {f3(v[f'{reg}_pointing_hit'].mean())}" for k, v in g.groupby("label")}
            L.append(f"| {XAI_MODELS[m]} | {DS[d]} | {reg} | {cell.get(0, '–')} | {cell.get(1, '–')} |")
    L += ["", "## Deletion / insertion (seed-1 checkpoints of A0 and MaxViT-T; 20 steps; ImageNet-mean baseline; 3 random orders)", "",
          "| Model | Dataset | Images | Deletion AUC (saliency) | Deletion AUC (random) | Δ [95 % CI] | Insertion AUC (saliency) | "
          "Insertion AUC (random) | Δ [95 % CI] |", "|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for f in sorted((st.sc / "xai").glob("delins_*.jsonl")):
        rows += [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines()]
    di = pd.DataFrame([{"run": r["run"], "dataset": r["dataset"], "node_id": r["node_id"], "label": r["label"],
                        "del": r["deletion"]["auc"], "del_rand": r["deletion"]["random_auc_mean"],
                        "ins": r["insertion"]["auc"], "ins_rand": r["insertion"]["random_auc_mean"]} for r in rows])
    di["group_id"] = meta.loc[di.node_id, "group_id"].to_numpy()
    for run, sub_r in di.groupby("run"):
        m = "vmamba_t" if "_vmamba_t_" in run else "maxvit_t"
        for d, sub in sub_r.groupby("dataset"):
            bd = boot_mean(sub, ["del", "del_rand"], st.a.bootstrap, diff=("del", "del_rand"))
            bi = boot_mean(sub, ["ins", "ins_rand"], st.a.bootstrap, diff=("ins", "ins_rand"))
            metrics.setdefault("delins", {}).setdefault(m, {})[d] = {"run": run, "n": len(sub), "deletion": bd, "insertion": bi}
            L.append(f"| {XAI_MODELS[m]} | {DS[d]} | {len(sub)} | {f3(bd['del']['estimate'])} | {f3(bd['del_rand']['estimate'])} | "
                     f"{ci(bd['difference'])} | {f3(bi['ins']['estimate'])} | {f3(bi['ins_rand']['estimate'])} | {ci(bi['difference'])} |")
    L += ["", "Lower deletion AUC and higher insertion AUC than the random order mean the saliency ranking reaches the "
          "evidence the model uses faster than chance. Perturbed images are outside the training distribution, so these "
          "numbers depend on the mean-colour baseline and on perturbation artefacts."]
    gfile = st.sc / "gate_values_a3_val.json"
    if gfile.exists():
        g = json.loads(gfile.read_text())
        metrics["a3_gates_val"] = g
        L += ["", "## A3 gate values (Chaksu validation only; decision D5)", "",
              "| Run | Seed | Mean g | SD | Per-image mean g (min–max) | Channels g > 0.5 | Mean g normal / suspect | Max |Δp| vs saved |",
              "|---|---|---|---|---|---|---|---|"]
        for r, v in g["runs"].items():
            o = v["overall"]
            L.append(f"| {r} | {v['seed']} | {o['mean']:.3f} | {o['std']:.3f} | {o['per_sample_mean_min']:.3f}–{o['per_sample_mean_max']:.3f} | "
                     f"{o['fraction_channels_gt_0_5']:.3f} | {v['label_0']['mean']:.3f} / {v['label_1']['mean']:.3f} | "
                     f"{v['reproduces_preds_val_max_abs_diff']:.4f} |")
        L += ["", "Gate coefficients are not feature contributions (those also depend on feature scale and the head) and say "
              "nothing about predictive benefit; A3 was not selected (validation ΔAUC +0.001277 [−0.014692, +0.017880])."]
    return L


def title_rule(st: Study, metrics: dict) -> list[str]:
    c = metrics["calibration"]["vmamba_t"]["targets"]["chaksu"]
    ece_ok = c["ece_delta"]["estimate"] < 0 and c["ece_delta"]["ci_high"] < 0
    bri_ok = c["brier_delta"]["estimate"] < 0 and c["brier_delta"]["ci_high"] < 0
    od = metrics["xai"]["vmamba_t"]["chaksu"]["od"]["difference"]
    point_ok = od["estimate"] > 0 and od["ci_low"] > 0
    dl = metrics["delins"]["vmamba_t"]["chaksu"]
    del_ok = dl["deletion"]["difference"]["estimate"] < 0 and dl["deletion"]["difference"]["ci_high"] < 0
    ins_ok = dl["insertion"]["difference"]["estimate"] > 0 and dl["insertion"]["difference"]["ci_low"] > 0
    conf, expl = ece_ok and bri_ok, point_ok and del_ok and ins_ok
    metrics["title_rule"] = {"confidence_aware": conf, "explainable": expl, "ece_ok": ece_ok, "brier_ok": bri_ok,
                             "pointing_ok": point_ok, "deletion_ok": del_ok, "insertion_ok": ins_ok}
    yes = lambda b: "met" if b else "**not met**"  # noqa: E731
    return ["# Title decision (plan rule, decision D6; operationalisation recorded before results)", "",
            "Working title: *Explainable and Confidence-Aware Vision Mamba for Glaucoma Classification from Retinal Fundus Images*.",
            "Cohort: Chaksu test; model: A0. A criterion is met only if the point estimate is better and the 95 % paired "
            "cluster-bootstrap CI of the difference excludes 0.", "",
            f"- Confidence-Aware: ECE {yes(ece_ok)} (Δ {ci(c['ece_delta'])}); Brier {yes(bri_ok)} (Δ {ci(c['brier_delta'])}) "
            f"→ keep 'Confidence-Aware': **{'yes' if conf else 'no — flagged for discussion'}**.",
            f"- Explainable: OD pointing vs random {yes(point_ok)} (Δ {ci(od)}); deletion vs random {yes(del_ok)} "
            f"(Δ {ci(dl['deletion']['difference'])}); insertion vs random {yes(ins_ok)} (Δ {ci(dl['insertion']['difference'])}) "
            f"→ keep 'Explainable': **{'yes' if expl else 'no — flagged for discussion'}**.", "",
            "The title is not changed here; any 'no' is a flag for the authors' decision. The 'Explainable' criteria were "
            "evaluated with the pre-declared Grad-CAM target (VMamba-T last stage; see the target-layer limitation in "
            "xai_evaluation.md)."]


def localizer_report(st: Study, metrics: dict) -> list[str]:
    p = Path(st.a.papila_localizer) / "papila_localizer_eval.csv"
    df = pd.read_csv(p)
    L = ["# PAPILA optic-disc localizer evaluation (per expert, decision D4)", "",
         "Localizer trained on Chaksu train only (Checkpoint 2); PAPILA is external for it. Hit = predicted centre inside "
         "that expert's rasterised disc; normalised error = distance to that expert's disc centroid / equivalent "
         "diameter. Experts are never merged. Contour rasterisation follows the dataset's helper convention; alignment "
         "checks: `reports/checkpoint3/papila_contour_alignment.json`.", "",
         "| Partition | Images | Low confidence | Hit rate exp1 | Hit rate exp2 | Mean norm. error exp1 | exp2 | Median exp1 | exp2 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for split, g in [*df.groupby("split"), ("all", df)]:
        L.append(f"| {split} | {len(g)} | {int(g.low_confidence.sum())} | {g.hit_exp1.mean():.3f} | {g.hit_exp2.mean():.3f} | "
                 f"{g.normalised_error_exp1.mean():.4f} | {g.normalised_error_exp2.mean():.4f} | "
                 f"{g.normalised_error_exp1.median():.4f} | {g.normalised_error_exp2.median():.4f} |")
        metrics.setdefault("papila_localizer", {})[str(split)] = {"n": int(len(g)), "hit_exp1": float(g.hit_exp1.mean()),
                                                                  "hit_exp2": float(g.hit_exp2.mean())}
    return L


def error_report(st: Study, metrics: dict) -> list[str]:
    L = ["# Error analysis (A0 ensemble at the frozen Chaksu-validation threshold)", "",
         "| Test partition | Images | Positives | TP | FP | TN | FN | Sensitivity | Specificity |", "|---|---|---|---|---|---|---|---|---|"]
    for d in TARGETS:
        r, e = st.evaluate("vmamba_t", "chaksu", d)
        c = r["ensemble"]["confusion"]
        L.append(f"| {DS[d]} | {r['ensemble']['n']} | {r['ensemble']['positives']} | {c['tp']} | {c['fp']} | {c['tn']} | "
                 f"{c['fn']} | {f3(r['ensemble']['sensitivity'])} | {f3(r['ensemble']['specificity'])} |")
    r, e = st.evaluate("vmamba_t", "chaksu", "chaksu")
    thr = r["ensemble"]["threshold"]
    e = e.assign(pred=(e.prob >= thr).astype(int))
    L += ["", "Chaksu test by camera (counts; cameras with < 10 positives are not interpretable):", "",
          "| Camera | Images | Positives | FP | FN | AUC |", "|---|---|---|---|---|---|"]
    for cam, g in e.groupby("camera"):
        L.append(f"| {cam} | {len(g)} | {int(g.label.sum())} | {int(((g.pred == 1) & (g.label == 0)).sum())} | "
                 f"{int(((g.pred == 0) & (g.label == 1)).sum())} | {f3(M.roc_auc(g.label, g.prob))} |")
    L += ["", "Exact-duplicate sensitivity (one representative per exact-duplicate set):", ""]
    for d in TARGETS:
        s = st.evaluate("vmamba_t", "chaksu", d)[0]["exact_duplicate_sensitivity"].get(d, {})
        if s:
            L.append(f"- {DS[d]}: {s['n_primary']} → {s['n_sensitivity']} images, AUC {f3(s['roc_auc_sensitivity'])}.")
    L += ["", "No patient, eye, hospital or camera identity is derived from filenames or burned-in text; camera is the "
          "source-provided Chaksu device. Error galleries: `reports/checkpoint3/figures/failures_*.png`."]
    return L


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--c2-runs", required=True)
    ap.add_argument("--session-c", required=True)
    ap.add_argument("--papila-localizer", required=True)
    ap.add_argument("--log-root", required=True)
    ap.add_argument("--out", default=str(REPO / "reports" / "checkpoint3"))
    ap.add_argument("--bootstrap", type=int, default=S.DEFAULT_B)
    a = ap.parse_args(argv)
    from src.predict import TestLockError, log_test_access

    if not a.final:
        raise TestLockError("reading test-partition predictions requires --final (logged)")
    for name, purpose in (("checkpoint2", "Checkpoint 3 analysis of Checkpoint 2 Chaksu test predictions (calibration, transfer matrix)"),
                          ("checkpoint3_zeroshot", "Checkpoint 3 evaluation of zero-shot predictions"),
                          ("checkpoint3_indomain", "Checkpoint 3 evaluation of in-domain/transfer-matrix predictions"),
                          ("checkpoint3_xai", "Checkpoint 3 evaluation of XAI metric files"),
                          ("checkpoint3_localizer", "Checkpoint 3 PAPILA localizer evaluation")):
        f = REPO / "configs/test_access" / f"{name}.yaml"
        log_test_access(Path(a.log_root), f, purpose, yaml.safe_load(f.read_text())["runs"], action="evaluate")
    st = Study(a)
    metrics: dict = {"bootstrap": {"B": a.bootstrap, "seed": S.DEFAULT_SEED}}
    docs = {"external_generalization.md": external_reports(st, metrics),
            "calibration.md": calibration_reports(st, metrics),
            "xai_evaluation.md": xai_reports(st, metrics),
            "localizer_papila.md": localizer_report(st, metrics),
            "error_analysis.md": error_report(st, metrics)}
    docs["title_decision.md"] = title_rule(st, metrics)
    for name, lines in docs.items():
        (st.out / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    (st.out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=lambda o: o if not isinstance(o, np.generic)
                                                    else o.item()) + "\n", encoding="utf-8")
    print("reports written:", ", ".join(docs), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
