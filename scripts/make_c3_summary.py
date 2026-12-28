"""Checkpoint 3 summary documents from metrics.json and the saved session outputs (CPU; reads no new data).

    python scripts/make_c3_summary.py --session-c <dir> --c2-runs <dir> [--out reports/checkpoint3] [--access-logs f ...]

Writes statistical_analysis.md, reproducibility.md (commits, environment, SHA-256 of every Checkpoint 3 prediction,
XAI and model artifact, commands, test-access entries) and final_results_summary.md. Numbers come from metrics.json
written by scripts/make_c3_reports.py; nothing is transcribed by hand.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

DS = {"chaksu": "Chaksu", "papila": "PAPILA", "acrima": "ACRIMA", "rimone_dl": "RIM-ONE-DL"}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ci(d) -> str:
    return f"{d['estimate']:.3f} [{d['ci_low']:.3f}, {d['ci_high']:.3f}]"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session-c", required=True)
    ap.add_argument("--c2-runs", required=True)
    ap.add_argument("--out", default=str(REPO / "reports" / "checkpoint3"))
    ap.add_argument("--access-logs", nargs="*", default=[])
    ap.add_argument("--session-label", default="Kaggle glaucoma-run Session C")
    a = ap.parse_args(argv)
    out, sc = Path(a.out), Path(a.session_c)
    m = json.loads((out / "metrics.json").read_text())
    ev = m["evaluations"]
    # ---------------- statistical analysis
    st = ["# Statistical analysis (Checkpoint 3)", "",
          f"- Confidence intervals: stratified cluster bootstrap over `group_id` (strata all-negative / all-positive / mixed "
          f"clusters; whole clusters resampled; every image keeps its own label), {m['bootstrap']['B']} replicates, seed "
          f"{m['bootstrap']['seed']}, percentile 95 %. Replicates where a metric is undefined are counted and excluded.",
          "- Sampling units: PAPILA = patient-level (verified patient IDs; both eyes of a patient form one cluster); "
          "Chaksu, ACRIMA and RIM-ONE-DL = image-level, clustered by dependence group (never verified patients; "
          "unrecognised same-subject images make intervals optimistic).",
          "- Paired comparisons (zero-shot vs in-domain drop; calibrated vs uncalibrated; saliency vs random control) use the "
          "same replicate draws for both quantities on identical cohorts.",
          "- Seed variability is reported separately as the mean ± SD of per-seed AUCs. Ensemble CIs are conditional on the "
          "trained checkpoints and do not capture training uncertainty.",
          "- Hypothesis tests remain deferred by the frozen protocol: no p-values, no DeLong (clusters of size > 1 exist), "
          "no Holm correction; differences are described by estimates and intervals only.",
          "- Thresholds, temperatures, checkpoints and every analysis setting come from validation data or were fixed before "
          "the outputs existed (execution plan §6); none was fitted or tuned on a test partition.", "",
          "| Comparison | Cohort | Estimate [95 % CI] |", "|---|---|---|"]
    for mdl, dd in m.get("drop", {}).items():
        for d, v in dd.items():
            st.append(f"| {mdl}: zero-shot − in-domain AUC | {DS[d]} test | {ci(v)} |")
    for mdl, c in m.get("calibration", {}).items():
        for d, v in c["targets"].items():
            st.append(f"| {mdl}: ECE calibrated − uncalibrated | {DS[d]} test | {ci(v['ece_delta'])} |")
    (out / "statistical_analysis.md").write_text("\n".join(st) + "\n", encoding="utf-8")
    # ---------------- reproducibility
    env = json.loads((sc / "run_env.json").read_text()) if (sc / "run_env.json").exists() else {}
    arts = sorted([p for p in sc.rglob("*") if p.is_file() and p.suffix in (".parquet", ".csv", ".jsonl", ".json", ".npz", ".pt")
                   and "pilot" not in p.parts])
    hashes = {p.relative_to(sc).as_posix(): sha(p) for p in arts}
    (out / "artifact_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    logs = []
    for f in a.access_logs:
        logs += [json.loads(l) for l in Path(f).read_text(encoding="utf-8").splitlines() if l.strip()]
    rp = ["# Reproducibility (Checkpoint 3)", "",
          f"- GPU outputs: {a.session_label}; project commit `{env.get('project_commit', 'see session run_env.json')}`; "
          f"torch {env.get('torch', '?')}, CUDA {env.get('torch_cuda', '?')}, {env.get('gpu', '?')} × {env.get('gpu_count', '?')}; "
          f"VMamba commit `{env.get('vmamba_commit', '?')}`.",
          "- Frozen inputs: manifest `c33e85b6…`, protocol v1.0, `configs/final_model.yaml` (A0), Checkpoint 2 checkpoints "
          "from private dataset `glaucoma-c2-final` v1 (checksum-verified in the session).",
          f"- {len(hashes)} Checkpoint 3 artifacts hashed in `reports/checkpoint3/artifact_hashes.json` (SHA-256).", "",
          "## Regenerate every Checkpoint 3 table, figure and report (CPU, from saved predictions; no retraining)", "",
          "```",
          "python scripts/papila_localizer_eval.py --centres <localizer_papila>/centres_papila_*.csv --out <localizer_papila>",
          "python scripts/make_c3_reports.py --final --c2-runs <eval_c2/runs> --session-c <session_c> \\",
          "    --papila-localizer <localizer_papila> --log-root <eval log dir>",
          "python scripts/make_c3_galleries.py --final --c2-runs <eval_c2/runs> --session-c <session_c> --log-root <eval log dir>",
          "python scripts/make_c3_summary.py --session-c <session_c> --c2-runs <eval_c2/runs> --access-logs <logs...>",
          "```", "",
          "Expensive steps (GPU, Kaggle notebook `MODE=\"session_c\"`): pilot, in-domain training (`configs/matrix/c3_indomain.txt`), "
          "locked inference (`src.predict --final --target-dataset`), XAI (`scripts/run_xai.py`), A3 validation gates.", "",
          f"## Test-partition access entries ({len(logs)})", "", "| Time | Purpose | Action / target | Runs |", "|---|---|---|---|"]
    for e in logs:
        rp.append(f"| {e['time']} | {e.get('purpose', '')} | {e.get('action', e.get('target_dataset', e.get('split', '')))} | {len(e.get('runs', []))} |")
    (out / "reproducibility.md").write_text("\n".join(rp) + "\n", encoding="utf-8")
    # ---------------- final results summary
    a0 = ev["vmamba_t"]
    fs = ["# Checkpoint 3 results summary (generated from metrics.json)", "",
          "Final model A0 (global-only VMamba-T, 5-seed ensemble) was fixed on validation in Checkpoint 2; the gated dual-view "
          "model (A3) was implemented and evaluated but did not meet the pre-declared selection criterion. Two of the six "
          "planned datasets (ORIGA, REFUGE2) remain ineligible (labels unverified), so results cover four datasets.", "",
          "| Test partition | A0 ensemble AUC [95 % CI] | MaxViT-T ensemble AUC [95 % CI] | In-domain VMamba-T AUC |", "|---|---|---|---|"]
    for d in DS:
        a0e = a0["chaksu"][d]["ensemble"]
        mxe = ev["maxvit_t"]["chaksu"][d]["ensemble"]
        ind = ev["vmamba_t"][d][d]["ensemble"]["roc_auc"] if d != "chaksu" else a0e["roc_auc"]
        fs.append(f"| {DS[d]} ({'in-domain' if d == 'chaksu' else 'zero-shot'}) | {a0e['roc_auc']:.3f} [{a0e['roc_auc_ci']['ci_low']:.3f}, "
                  f"{a0e['roc_auc_ci']['ci_high']:.3f}] | {mxe['roc_auc']:.3f} [{mxe['roc_auc_ci']['ci_low']:.3f}, "
                  f"{mxe['roc_auc_ci']['ci_high']:.3f}] | {ind:.3f} |")
    tr = m.get("title_rule", {})
    fs += ["", f"- Title rule (plan, D6): keep 'Confidence-Aware' = {tr.get('confidence_aware')}; keep 'Explainable' = "
           f"{tr.get('explainable')} (see title_decision.md).",
           "- Confirmed results: Chaksu test (Checkpoint 2), external zero-shot and in-domain test partitions, calibration on "
           "Chaksu-validation temperatures, Grad-CAM metrics. Exploratory: per-camera and small-subgroup figures, A3 "
           "validation gates. Deferred: A3 Grad-CAM, exact MAC accounting, ORIGA/REFUGE2.",
           "- Limitations: endpoint differences between datasets; crop datasets change the field of view; ViT-S/16 uses "
           "ImageNet-21k pretraining; only PAPILA has verified patient identity; near-duplicate detection is not exhaustive; "
           "FOV masking is not complete de-identification; saliency alignment is an anatomical association, not clinical "
           "reasoning; Chaksu test data were accessed in Checkpoint 2, so they are not an untouched test set."]
    (out / "final_results_summary.md").write_text("\n".join(fs) + "\n", encoding="utf-8")
    print("summary documents written", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
