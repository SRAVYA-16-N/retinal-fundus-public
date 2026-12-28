"""Verify Session A outputs (read-only): completion hashes, validation predictions, fingerprints, budgets, protocol
identity across seeds, crop provenance, recomputed selections, preflight results.

    python scripts/verify_session_a.py <session output dir> <reused runs dir> <repo> <out json>
"""
import hashlib, json, sys
from pathlib import Path
import pandas as pd
D, REUSE, REPO, OUTJ = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts"))
import make_jobs as MJ, run_matrix as RM
from report_lr_grid import choose
from src.data.datasets import read_manifest
from src.train import PROTOCOL_KEYS
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
m = read_manifest()
ch = m[(m.dataset == "chaksu") & (m.binary_eligible == "true")]
val, test = set(ch[ch.split == "val"].node_id), set(m[m.split == "test"].node_id)
summ = json.loads((D / "runs/campaign_summary.json").read_text())
crop_ref = json.loads((REPO / "configs/crop_reference.json").read_text())
lr = MJ._chosen(REPO / "reports/lr_grid.json")
issues, rows = [], []
def check(d, expect_commit):
    r = {"run": d.name}
    try: r["status"] = RM.completion_status(d)
    except RM.StaleCompletion as e: r["status"] = f"STALE {e}"
    if r["status"] != "complete": issues.append(f"{d.name}: {r['status']}"); return r
    cfg = json.loads((d / "config.json").read_text()); c = cfg["config"]
    done = json.loads((d / "COMPLETE.json").read_text())
    p = pd.read_parquet(d / "preds_val.parquet")
    h = pd.read_csv(d / "history.csv")
    r.update(model=c["model"], views=c["views"], fusion=c.get("fusion"), exp=c["experiment"], seed=c["seed"], lr=c["lr"],
             epochs_cap=c["epochs"], patience=c["patience"], epochs_run=len(h), best_epoch=done["best_epoch"],
             best_auc=done["best_val_auc"], skipped=done["skipped_steps"], commit=cfg["fingerprints"]["code"]["commit"][:7],
             workers=c["num_workers"], s_epoch=round(h.seconds.mean(), 1), peak=h.peak_mem_gib.max())
    ok_p = set(p.node_id) == val and p.node_id.is_unique and len(p) == 201 and not (set(p.node_id) & test)
    if not ok_p: issues.append(f"{d.name}: validation predictions incomplete/wrong")
    if not (p.checkpoint_sha256 == sha(d / "best.pt")).all(): issues.append(f"{d.name}: checkpoint hash mismatch in preds")
    if cfg["fingerprints"]["data"]["manifest_sha256_lf"][:8] != "c33e85b6": issues.append(f"{d.name}: manifest")
    if expect_commit and not cfg["fingerprints"]["code"]["commit"].startswith(expect_commit): issues.append(f"{d.name}: commit {r['commit']}")
    if c["epochs"] != 30 or c["patience"] != 7: issues.append(f"{d.name}: budget")
    if c["views"] != "global":
        cr = cfg["fingerprints"]["data"].get("crops", {})
        bad = [k for k in ("local_sha256", "crop_info_sha256", "localizer_sha256", "r", "rule", "n", "code_sha256_lf") if cr.get(k) != crop_ref.get(k)]
        if bad or cr.get("source") != "crop_cache" or cr.get("oracle"): issues.append(f"{d.name}: crop provenance {bad}")
        r["crops"] = "ref" if not bad else f"BAD {bad}"
    if list((d).glob("FAILED_*.json")): r["failed_records"] = len(list(d.glob("FAILED_*.json")))
    if (d / "last.pt").exists(): issues.append(f"{d.name}: last.pt not pruned")
    r["proto"] = {k: cfg["protocol"].get(k) for k in PROTOCOL_KEYS if k != "seed"}
    return r
for rid, j in summ["jobs"].items():
    if j["state"] != "complete": issues.append(f"{rid}: summary state {j['state']}")
    rows.append(check(D / "runs" / rid, "5d597d4"))
for rid in json.loads((REUSE.parent / "checkpoint_inputs_manifest.json").read_text())["reused_seed1_runs"]:
    rows.append({**check(REUSE / rid, "593a58c"), "reused": True})
df = pd.DataFrame(rows)
# same protocol (except seed) across seeds of each configuration
groups = {}
for r in rows:
    key = (r.get("exp"), r.get("model"), r.get("views"), r.get("fusion"), r.get("lr"))
    groups.setdefault(key, []).append(json.dumps(r.get("proto"), sort_keys=True))
for k, v in groups.items():
    if len(set(v)) != 1: issues.append(f"protocol differs across seeds for {k}")
seeds = df.groupby(["exp", "model", "views"]).seed.apply(lambda s: sorted(s)).to_dict()
# recompute selections from COMPLETE.json values
def auc(m_, s, lr_, cfg="baseline"):
    sub = df[(df.exp == cfg) & (df.model == m_) & (df.seed == s) & (abs(df.lr - lr_) < 1e-12)]
    return float(sub.best_auc.iloc[0])
means = {mm: sum(auc(mm, s, lr[mm]) for s in MJ.SEEDS[:3]) / 3 for mm in MJ.NON_STATE_SPACE}
best = sorted(MJ.NON_STATE_SPACE, key=lambda x: (-means[x], MJ.PARAMS_M[x]))[0]
sel = json.loads((D / "runs/selections/best_non_state_space.json").read_text())
if sel["best_non_state_space"] != best or any(abs(sel["mean_val_auc"][k] - v) > 1e-12 for k, v in means.items()): issues.append("best_non_state_space recompute mismatch")
g = df[(df.exp == "ablation_a3") & (df.seed == MJ.SEEDS[0])]
c3 = choose(pd.DataFrame({"model": "vmamba_t", "lr": g.lr, "status": "complete", "run_id": g.run, "best_val_auc": g.best_auc}))["vmamba_t"]
a3sel = json.loads((D / "runs/selections/a3_lr.json").read_text())
if c3["chosen_lr"] != a3sel["chosen_lr"]: issues.append("a3 recompute mismatch")
ic = json.loads((D / "interrupt_check/interrupt_check.json").read_text())
integ = json.loads((D / "integration/integration_report.json").read_text())
out = {"n_session_runs": len(summ["jobs"]), "n_reused": int(df.get("reused", pd.Series()).fillna(False).sum()), "issues": issues,
       "best_non_state_space": best, "means": means, "a3_grid": g[["lr", "best_auc", "epochs_run", "best_epoch"]].to_dict("records"),
       "a3_chosen": c3["chosen_lr"], "interrupt_check_passed": ic["passed"], "interrupt_jobs": {k: v["passed"] for k, v in ic["jobs"].items()},
       "interrupt_leftovers": {k: v["cleanup"] for k, v in ic["jobs"].items()}, "measured": {k: {x: v[x] for x in ("first", "steady_max")} for k, v in ic["measured"].items()},
       "integration": {k: (v.get("passed") if isinstance(v, dict) else v) for k, v in integ.items() if isinstance(v, dict)},
       "seeds": {str(k): v for k, v in seeds.items()}}
OUTJ.write_text(json.dumps(out, indent=2, default=str))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(df.drop(columns=["proto"]).sort_values(["exp", "model", "seed"]).to_string(index=False))
print(json.dumps({k: out[k] for k in ("n_session_runs", "n_reused", "issues", "best_non_state_space", "a3_chosen", "interrupt_check_passed", "interrupt_jobs", "integration")}, indent=1, default=str))
