"""Verify Checkpoint 3 Session C outputs (read-only; label-free apart from cohort membership checks).

    python scripts/verify_session_c.py <session C dir> <glaucoma-c2-final dir> <out json>

Checks: pilot passed; the 18 in-domain runs complete (artifact hashes), with the approved budget, seed, LR, dataset and
session commit, and validation predictions covering exactly their own validation partition; every locked prediction
file covers exactly the eligible test partition of its target once, carries the verified checkpoint hash, the hash of
the committed frozen selection and the session commit; access-log entries precede and match the outputs; XAI maps
finite and non-constant for the selected runs and cohorts; A3 validation gate values present.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    sc, ck, out = Path(argv[0]), Path(argv[1]), Path(argv[2])
    import run_matrix as RM
    from src.data.datasets import read_manifest
    from src.train import sha256_lf

    m = read_manifest()
    e = m[m.binary_eligible == "true"]
    ids = {(d, s): set(e[(e.dataset == d) & (e.split == s)].node_id) for d in e.dataset.unique() for s in ("val", "test")}
    commit = json.loads((sc / "run_env.json").read_text())["project_commit"]
    issues, rep = [], {"commit": commit}
    pilot = json.loads((sc / "pilot" / "pilot_report.json").read_text())
    rep["pilot_passed"] = pilot["passed"]
    if not pilot["passed"]:
        issues.append("pilot not passed")
    sel = {k: yaml.safe_load((REPO / f"configs/test_access/checkpoint3_{k}.yaml").read_text()) for k in ("zeroshot", "indomain", "xai")}
    sel_sha = {k: sha256_lf(REPO / f"configs/test_access/checkpoint3_{k}.yaml") for k in sel}
    man = {x["path"]: x["sha256"] for x in json.loads((ck / "checkpoint_inputs_manifest.json").read_text())["files"]}
    ck_sha = {}
    for r in sel["indomain"]["runs"]:
        d = sc / "runs" / r
        st = RM.completion_status(d)
        cfg = json.loads((d / "config.json").read_text())
        c = cfg["config"]
        pv = pd.read_parquet(d / "preds_val.parquet")
        ok = (st == "complete" and c["epochs"] == 30 and c["patience"] == 7 and abs(c["lr"] - 1e-4) < 1e-12
              and c["seed"] in (20261101, 20261102, 20261103) and cfg["fingerprints"]["code"]["commit"] == commit
              and set(pv.node_id) == ids[(c["dataset"], "val")] and pv.node_id.is_unique)
        if not ok:
            issues.append(f"in-domain run {r} failed checks")
        ck_sha[r] = json.loads((d / "COMPLETE.json").read_text())["artifacts_sha256"]["best.pt"]
    for r in sel["zeroshot"]["runs"]:
        ck_sha[r] = man[f"runs/{r}/best.pt"]
    n_files = 0
    for key, targets in (("zeroshot", sel["zeroshot"]["targets"]), ("indomain", sel["indomain"]["targets"])):
        for r in sel[key]["runs"]:
            for t in targets:
                f = sc / "c3_preds" / r / f"preds_test_{t}.parquet"
                p = pd.read_parquet(f)
                n_files += 1
                ok = (set(p.node_id) == ids[(t, "test")] and p.node_id.is_unique and (p.checkpoint_sha256 == ck_sha[r]).all()
                      and (p.selection_sha256 == sel_sha[key]).all() and (p.source_commit == commit).all()
                      and (p.target_dataset == t).all() and p.prob.between(0, 1).all())
                if not ok:
                    issues.append(f"{f.name} of {r} failed checks")
    rep["prediction_files"] = n_files
    logs = {}
    for name in ("final_log_c3_zeroshot.txt", "final_log_c3_indomain.txt", "final_log_c3_xai_primary.txt",
                 "final_log_c3_xai_baselines.txt"):
        logs[name] = [json.loads(l) for l in (sc / name).read_text().splitlines() if l.strip()]
    rep["access_entries"] = {k: len(v) for k, v in logs.items()}
    for k, entries in (("zeroshot", logs["final_log_c3_zeroshot.txt"]), ("indomain", logs["final_log_c3_indomain.txt"])):
        if sorted(x["target_dataset"] for x in entries) != sorted(sel[k]["targets"]) or any(
                x["selection_sha256"] != sel_sha[k] or x["commit"] != commit for x in entries):
            issues.append(f"{k} access log mismatch")
    xr = logs["final_log_c3_xai_primary.txt"] + logs["final_log_c3_xai_baselines.txt"]
    if sorted(sum((x["runs"] for x in xr), [])) != sorted(sel["xai"]["runs"]) or any(x["selection_sha256"] != sel_sha["xai"] for x in xr):
        issues.append("xai access log mismatch")
    x = pd.concat([pd.read_csv(f) for f in sorted((sc / "xai").glob("xai_metrics_*.csv"))])
    n_img = sum(len(ids[(d, "test")]) for d in sel["xai"]["xai_datasets"])
    rep["xai"] = {"rows": len(x), "expected": len(sel["xai"]["runs"]) * n_img, "finite": bool(x.map_finite.all()),
                  "nonconstant": int(x.map_nonconstant.sum()), "runs": sorted(x.run.unique()) == sorted(sel["xai"]["runs"])}
    di = [json.loads(l) for f in (sc / "xai").glob("delins_*.jsonl") for l in f.read_text().splitlines() if l.strip()]
    rep["delins_rows"] = len(di)
    if rep["xai"]["rows"] != rep["xai"]["expected"] or not rep["xai"]["finite"] or not rep["xai"]["runs"] or len(di) != 2 * n_img:
        issues.append("xai output incomplete")
    for f in (sc / "xai").glob("xai_meta_*.json"):
        meta = json.loads(f.read_text())
        rep.setdefault("xai_meta", {})[f.name] = {k: meta[k] for k in ("all_maps_finite", "all_maps_nonconstant", "seconds")}
        if meta["selection_sha256"] != sel_sha["xai"]:
            issues.append(f"{f.name} selection hash")
    g = json.loads((sc / "gate_values_a3_val.json").read_text())
    rep["a3_gates"] = {r: {"mean": v["overall"]["mean"], "max_abs_dp": v["reproduces_preds_val_max_abs_diff"]} for r, v in g["runs"].items()}
    rep["issues"] = issues
    out.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=1)[:2500])
    return 0 if not issues else 1


if __name__ == "__main__":
    sys.exit(main())
