"""Synthetic Session C outputs for tests: random probabilities on real manifest node ids (no real predictions).

    python tests/fixtures/make_c3_synthetic.py <out dir> <repo>
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
REPO = Path(sys.argv[2]); OUT = Path(sys.argv[1]); sys.path.insert(0, str(REPO))
from src.data.datasets import read_manifest
m = read_manifest(); e = m[m.binary_eligible == "true"]
rng = np.random.default_rng(0)
g2 = yaml.safe_load(open(REPO / "configs/test_access/checkpoint2.yaml"))["groups"]
gi = yaml.safe_load(open(REPO / "configs/test_access/checkpoint3_indomain.yaml"))["groups"]
def preds(ds, split, run):
    r = e[(e.dataset == ds) & (e.split == split)]
    y = r.label.astype(int).to_numpy()
    p = np.clip(0.5 + 0.3 * (y - 0.5) + rng.normal(0, 0.2, len(y)), 0.01, 0.99)
    return pd.DataFrame({"node_id": r.node_id.to_numpy(), "dataset": ds, "label": y, "prob": p, "run_id": run, "split": split})
for run in g2["A0"] + g2["maxvit_t"]:
    d = OUT / "c2_runs" / run; d.mkdir(parents=True, exist_ok=True)
    preds("chaksu", "val", run).to_parquet(d / "preds_val.parquet"); preds("chaksu", "test", run).to_parquet(d / "preds_test.parquet")
    for t in ("papila", "acrima", "rimone_dl"):
        c = OUT / "sc" / "c3_preds" / run; c.mkdir(parents=True, exist_ok=True); preds(t, "test", run).to_parquet(c / f"preds_test_{t}.parquet")
for key, runs in gi.items():
    ds = key.split("_", 2)[-1] if key.count("_") > 1 else key.split("_")[-1]
    ds = [x for x in ("papila", "acrima", "rimone_dl") if key.endswith(x)][0]
    for run in runs:
        d = OUT / "sc" / "runs" / run; d.mkdir(parents=True, exist_ok=True); preds(ds, "val", run).to_parquet(d / "preds_val.parquet")
        for t in ("chaksu", "papila", "acrima", "rimone_dl"):
            c = OUT / "sc" / "c3_preds" / run; c.mkdir(parents=True, exist_ok=True); preds(t, "test", run).to_parquet(c / f"preds_test_{t}.parquet")
xs = yaml.safe_load(open(REPO / "configs/test_access/checkpoint3_xai.yaml"))
rows, dl = [], []
for run in xs["runs"]:
    model = run.split("baseline_")[1].split("_chaksu")[0]
    for ds, regs in (("chaksu", ["od", "oc"]), ("rimone_dl", ["od", "oc"]), ("papila", ["od_exp1", "oc_exp1", "od_exp2", "oc_exp2"])):
        for _, r in e[(e.dataset == ds) & (e.split == "test")].iterrows():
            rec = {"run": run, "model": model, "dataset": ds, "node_id": r.node_id, "label": int(r.label), "map_finite": True, "map_nonconstant": True}
            for g in regs:
                a = rng.uniform(0.01, 0.05); mr = min(1, a * rng.uniform(1, 6))
                rec.update({f"{g}_mass_ratio": mr, f"{g}_area_ratio": a, f"{g}_enrichment": mr / a, f"{g}_pointing_hit": bool(rng.random() < 0.5)})
            rows.append(rec)
            if run in xs["delins_runs"]:
                dl.append({"run": run, "dataset": ds, "node_id": r.node_id, "label": int(r.label),
                           "deletion": {"auc": rng.uniform(0.2, 0.4), "random_auc_mean": rng.uniform(0.3, 0.5)},
                           "insertion": {"auc": rng.uniform(0.5, 0.8), "random_auc_mean": rng.uniform(0.4, 0.6)}})
(OUT / "sc" / "xai").mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(OUT / "sc" / "xai" / "xai_metrics_primary.csv", index=False)
open(OUT / "sc" / "xai" / "delins_primary.jsonl", "w").write("\n".join(json.dumps(x) for x in dl) + "\n")
gv = {"runs": {r: {"seed": 1, "overall": {"mean": .5, "std": .1, "per_sample_mean_min": .45, "per_sample_mean_max": .55, "fraction_channels_gt_0_5": .5},
                   "label_0": {"mean": .5}, "label_1": {"mean": .5}, "reproduces_preds_val_max_abs_diff": .001} for r in g2["A3"]}}
json.dump(gv, open(OUT / "sc" / "gate_values_a3_val.json", "w"))
pl = e[e.dataset == "papila"]
pd.DataFrame({"node_id": pl.node_id, "split": pl.split, "low_confidence": False, "hit_exp1": True, "hit_exp2": True,
              "normalised_error_exp1": 0.05, "normalised_error_exp2": 0.05}).to_csv(OUT / "papila_localizer_eval.csv", index=False)
print("synthetic outputs written")
