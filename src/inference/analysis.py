"""Batch summaries for the screening app. Labels (optional) come from the user's CSV; nothing is fitted on them.

With labels, metrics reuse src.metrics / src.calibration so they match the project's reported definitions. The
threshold is always the frozen Chaksu-validation one; it is never re-chosen on the uploaded batch.
"""

from __future__ import annotations

import csv
import io
import math

import numpy as np

POSITIVE = {"1", "glaucoma", "g", "yes", "y", "true", "positive", "suspect", "glaucoma suspect"}
NEGATIVE = {"0", "normal", "n", "no", "false", "negative", "healthy", "non-glaucoma", "non glaucoma"}


def parse_labels(data: bytes) -> tuple[dict[str, int], list[str]]:
    """CSV with a filename column and a label column (0/1 or words). Returns ({filename: label}, problems)."""
    text = data.decode("utf-8-sig", errors="replace")
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return {}, ["labels file is empty"]
    head = [h.strip().lower() for h in rows[0]]
    fcol = next((i for i, h in enumerate(head) if h in ("filename", "file", "image", "name", "image_id")), None)
    lcol = next((i for i, h in enumerate(head) if h in ("label", "glaucoma", "class", "target", "y")), None)
    body = rows[1:]
    if fcol is None or lcol is None:  # headerless two-column file
        fcol, lcol, body = 0, 1, rows
    out, problems = {}, []
    for k, r in enumerate(body, start=1):
        if len(r) <= max(fcol, lcol) or not r[fcol].strip():
            continue
        v = r[lcol].strip().lower()
        if v in POSITIVE:
            out[r[fcol].strip()] = 1
        elif v in NEGATIVE:
            out[r[fcol].strip()] = 0
        else:
            problems.append(f"row {k}: label {r[lcol]!r} is not 0/1 or glaucoma/normal")
    return out, problems


def match_labels(names: list[str], labels: dict[str, int]) -> dict[str, int]:
    """Match by exact filename, then by name without folders, then case-insensitively."""
    by_base = {k.replace("\\", "/").rsplit("/", 1)[-1]: v for k, v in labels.items()}
    by_lower = {k.lower(): v for k, v in by_base.items()}
    out = {}
    for n in names:
        base = n.replace("\\", "/").rsplit("/", 1)[-1]
        for key, table in ((n, labels), (base, by_base), (base.lower(), by_lower)):
            if key in table:
                out[n] = table[key]
                break
    return out


def _histogram(p: np.ndarray, bins: int = 20) -> list[dict]:
    edges = np.linspace(0, 1, bins + 1)
    counts, _ = np.histogram(p, bins=edges)
    return [{"x0": float(edges[i]), "x1": float(edges[i + 1]), "n": int(counts[i])} for i in range(bins)]


def _roc(y: np.ndarray, p: np.ndarray) -> list[dict]:
    pts = [{"fpr": 0.0, "tpr": 0.0, "threshold": None}]
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    for t in np.unique(p)[::-1]:
        pred = p >= t
        pts.append({"fpr": float((pred & (y == 0)).sum() / n0), "tpr": float((pred & (y == 1)).sum() / n1),
                    "threshold": float(t)})
    return pts


def _clean(x):
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


def summarise(rows: list[dict], threshold: float) -> dict:
    """`rows`: per-image dicts with name, prob (calibrated), spread, suspected, fov_status, error, label (or None)."""
    ok = [r for r in rows if r.get("error") is None]
    p = np.array([r["prob"] for r in ok], dtype=float)
    out = {"n_files": len(rows), "n_scored": len(ok), "n_errors": len(rows) - len(ok),
           "n_suspected": int(sum(r["suspected"] for r in ok)),
           "n_fov_fallback": int(sum(str(r["fov_status"]).startswith("failed") for r in ok)),
           "threshold": threshold, "median_prob": float(np.median(p)) if len(p) else None,
           "mean_prob": float(np.mean(p)) if len(p) else None,
           "histogram": _histogram(p) if len(p) else [], "labels": None}
    lab = [r for r in ok if r.get("label") is not None]
    if lab:
        y = np.array([r["label"] for r in lab], dtype=np.int64)
        q = np.array([r["prob"] for r in lab], dtype=float)
        info = {"n": int(len(y)), "positives": int(y.sum()), "negatives": int(len(y) - y.sum())}
        if y.min() == y.max():
            info["note"] = "Only one class among the labelled images, so ROC, AUC and calibration need both classes."
            from src.metrics import thresholded
            info["at_threshold"] = thresholded(y, q, threshold)
        else:
            from src.calibration import reliability_bins, risk_coverage
            from src.metrics import brier, ece_equal_mass, roc_auc, thresholded

            bins = int(max(2, min(10, len(y) // 10)))
            info.update({"auc": roc_auc(y, q), "roc": _roc(y, q), "at_threshold": thresholded(y, q, threshold),
                         "brier": brier(y, q), "ece": ece_equal_mass(y, q, bins), "ece_bins": bins,
                         "reliability": reliability_bins(y, q, bins), "risk_coverage": risk_coverage(y, q, threshold)})
            raw = [r.get("prob_raw") for r in lab]
            if all(v is not None for v in raw):   # uncalibrated ensemble mean, for the raw-vs-scaled reliability plot
                qr = np.array(raw, dtype=float)
                info.update({"ece_raw": ece_equal_mass(y, qr, bins), "brier_raw": brier(y, qr),
                             "reliability_raw": reliability_bins(y, qr, bins)})
            if len(y) < 50:
                info["note"] = (f"Only {len(y)} labelled images: these estimates are very uncertain and are shown "
                                "without confidence intervals.")
        out["labels"] = info
    return _clean(out)
