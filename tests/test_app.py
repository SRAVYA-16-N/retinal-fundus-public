"""Screening app: inference layer (src/inference), config/backends and the HTTP API, on CPU.

Engine and API tests use a tiny stand-in network (no checkpoints). The VMamba runtime test needs the external VMamba
source and skips cleanly without it; the CUDA-kernel test skips on machines without CUDA.
"""

from __future__ import annotations

import copy
import io
import time
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from app.server import create_app  # noqa: E402
from src.inference.analysis import match_labels, parse_labels, summarise  # noqa: E402
from src.inference.backends import ModelBackend, VMambaBackend, make_backend, resolve_device  # noqa: E402
from src.inference.config import ConfigError, load_config, validate  # noqa: E402
from src.inference.engine import (LABEL_NEGATIVE, LABEL_POSITIVE, Calibration, ScreeningEngine,  # noqa: E402
                                  calibrate, read_image)


class RedModel(torch.nn.Module):
    """Glaucoma logit rises with mean red intensity: predictable probabilities for the tests."""

    def __init__(self, scale: float):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        z = x[:, 0].mean(dim=(1, 2)) * self.scale
        return torch.stack([torch.zeros_like(z), z], dim=1)


def fundus(red: int, size: int = 300) -> bytes:
    """Synthetic 'fundus': a bright disc on black (so FOV segmentation succeeds), encoded as PNG."""
    img = np.zeros((size, size, 3), np.uint8)
    yy, xx = np.mgrid[:size, :size]
    inside = (yy - size / 2) ** 2 + (xx - size / 2) ** 2 < (0.42 * size) ** 2
    img[inside] = (red, 90, 60)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


CAL = Calibration(threshold=0.5, temperature=2.0, threshold_calibrated=0.5, source="test")
PERF = {"chaksu": {"auc": 0.9, "ci": [0.8, 0.95], "n": 10, "positives": 3, "sensitivity": 0.7, "specificity": 0.8}}


def base_cfg() -> dict:
    cfg = copy.deepcopy(load_config(env={}))
    cfg["limits"] = {"max_file_mb": 5, "max_batch_files": 20, "allowed_extensions": [".jpg", ".jpeg", ".png"]}
    return cfg


def fake_backend(**kw) -> ModelBackend:
    args = dict(key="vmamba", label="VMamba-T", role="research", model="test_net", runs=["a", "b", "c"],
                device=torch.device("cpu"))
    return ModelBackend(**(args | kw))


@pytest.fixture()
def engine():
    return ScreeningEngine(base_cfg(), backend=fake_backend(), members=[RedModel(1.0), RedModel(2.0), RedModel(3.0)],
                           calibration=CAL, performance=PERF)


@pytest.fixture()
def client(engine):
    return TestClient(create_app(engine, load_in_background=False))


def wait(client, jid: str) -> dict:
    for _ in range(200):
        j = client.get(f"/api/jobs/{jid}").json()
        if j["state"] in ("done", "failed"):
            return j
        time.sleep(0.05)
    raise AssertionError("analysis did not finish")


def analyze(client, files, data=None, labels=None):
    parts = [("files", f) for f in files]
    if labels is not None:
        parts.append(("labels", ("labels.csv", labels, "text/csv")))
    return client.post("/api/analyze", files=parts, data=data or {"image_type": "full"})


# ---------------------------------------------------------------- engine and threshold logic
def test_engine_ensemble_calibration_and_decision(engine) -> None:
    hi = engine.predict(read_image(fundus(250)), image_type="full")
    lo = engine.predict(read_image(fundus(5)), image_type="full")
    assert hi.fov_status == "ok" and hi.preview.shape == (384, 384, 3)
    assert hi.prob_raw > lo.prob_raw and hi.suspected and not lo.suspected
    assert hi.label == LABEL_POSITIVE and lo.label == LABEL_NEGATIVE
    assert hi.prob_raw == pytest.approx(np.mean(hi.member_probs_raw))   # protocol ensemble = mean probability
    assert len(hi.member_probs) == 3 and hi.spread > 0 and hi.votes == 3 and lo.votes == 0
    q = engine.predict(read_image(fundus(250)), image_type="crop", quick=True)
    assert q.members_used == 1 and q.spread == 0.0 and q.fov_status == "not_applicable_crop"
    with pytest.raises(ValueError):
        engine.predict(read_image(fundus(250)), image_type="oct")


def test_temperature_scaling_never_changes_the_decision() -> None:
    t, T = 0.39986809641122817, 1.7843
    tc = calibrate(t, T)
    for p in np.linspace(0.001, 0.999, 999):
        assert (p >= t) == (calibrate(p, T) >= tc)
    assert calibrate(t, 1.0) == pytest.approx(t)


def test_decision_at_threshold_is_suspected() -> None:
    class Const(torch.nn.Module):
        def forward(self, x):
            z = torch.full((x.shape[0],), 0.0)     # softmax[1] = 0.5 exactly
            return torch.stack([torch.zeros_like(z), z], dim=1)

    eng = ScreeningEngine(base_cfg(), backend=fake_backend(), members=[Const()], calibration=CAL)
    p = eng.predict(read_image(fundus(100)))
    assert p.prob_raw == pytest.approx(0.5) and p.suspected and p.margin == pytest.approx(0.0, abs=1e-6)


def test_read_image_rejects_non_images() -> None:
    with pytest.raises(ValueError):
        read_image(b"not an image")


# ---------------------------------------------------------------- labels and summaries
def test_labels_parsing_and_matching() -> None:
    lab, probs = parse_labels(b"filename,label\na.png,1\nb.png,normal\nc.png,maybe\n")
    assert lab == {"a.png": 1, "b.png": 0} and len(probs) == 1
    assert match_labels(["folder/A.PNG", "b.png", "x.png"], lab) == {"folder/A.PNG": 1, "b.png": 0}
    headerless, _ = parse_labels(b"a.png,glaucoma\nb.png,0\n")
    assert headerless == {"a.png": 1, "b.png": 0}


def test_summary_with_and_without_both_classes() -> None:
    rows = [{"name": f"{i}", "prob": p, "spread": 0.0, "suspected": p >= 0.5, "fov_status": "ok", "error": None, "label": y}
            for i, (p, y) in enumerate([(0.9, 1), (0.8, 1), (0.3, 0), (0.6, 0), (0.1, 0)])]
    s = summarise(rows, 0.5)
    assert s["n_suspected"] == 3 and s["labels"]["auc"] == pytest.approx(1.0)  # both positives outrank every negative
    assert s["labels"]["at_threshold"]["confusion"] == {"tp": 2, "fp": 1, "tn": 2, "fn": 0}
    assert sum(b["n"] for b in s["histogram"]) == 5 and s["mean_prob"] == pytest.approx(0.54)
    one = summarise([dict(r, label=0) for r in rows], 0.5)["labels"]
    assert "auc" not in one and "note" in one
    assert summarise([dict(r, label=None) for r in rows], 0.5)["labels"] is None


def test_summary_reports_raw_and_scaled_reliability() -> None:
    rows = [{"name": f"{i}", "prob": calibrate(p, 2.0), "prob_raw": p, "spread": 0.0, "suspected": p >= 0.5,
             "fov_status": "ok", "error": None, "label": int(i % 3 == 0)} for i, p in enumerate(np.linspace(0.05, 0.95, 30))]
    L = summarise(rows, 0.5)["labels"]
    assert len(L["reliability_raw"]) == len(L["reliability"]) and L["ece_raw"] >= 0
    assert L["auc"] == pytest.approx(summarise([dict(r, prob=r["prob_raw"]) for r in rows], 0.5)["labels"]["auc"])


# ---------------------------------------------------------------- chunked selective scan (CPU speed-up)
def _naive_scan(u, delta, A, B, C, D, delta_bias):
    """The recurrence of VMamba's selective_scan_torch, written out token by token."""
    Bt, K, N, L = B.shape
    KC = u.shape[1]
    delta = torch.nn.functional.softplus(delta + delta_bias[..., None])
    Bx = B.repeat_interleave(KC // K, dim=1)
    Cx = C.repeat_interleave(KC // K, dim=1)
    x = torch.zeros(Bt, KC, N)
    ys = []
    for t in range(L):
        x = torch.exp(delta[:, :, t, None] * A) * x + (delta[:, :, t] * u[:, :, t])[..., None] * Bx[..., t]
        ys.append((x * Cx[..., t]).sum(-1))
    return torch.stack(ys, dim=2) + u * D[:, None]


@pytest.mark.parametrize("shape,chunk", [((2, 4, 3, 1, 257), None), ((1, 4, 2, 3, 64), 16), ((1, 4, 2, 1, 5), 4)])
def test_chunked_scan_matches_token_by_token_recurrence(shape, chunk) -> None:
    from src.inference.fast_scan import selective_scan_chunked

    torch.manual_seed(0)
    Bt, K, Cd, N, L = shape
    u, d = torch.randn(Bt, K * Cd, L), torch.randn(Bt, K * Cd, L)
    A, D, db = -torch.rand(K * Cd, N) * 3, torch.randn(K * Cd), torch.randn(K * Cd)
    B, C = torch.randn(Bt, K, N, L), torch.randn(Bt, K, N, L)
    ref = _naive_scan(u, d, A, B, C, D, db)
    out = selective_scan_chunked(u, d, A, B, C, D, db, True, True, chunk=chunk)
    assert out.shape == ref.shape and torch.allclose(out, ref, atol=1e-4, rtol=1e-5)


def test_config_rejects_unknown_cpu_scan() -> None:
    cfg = copy.deepcopy(load_config(env={}))
    assert cfg["vmamba"]["cpu_scan"] in ("chunked", "reference")
    cfg["vmamba"]["cpu_scan"] = "fast"
    with pytest.raises(ConfigError):
        validate(cfg)


# ---------------------------------------------------------------- config, backends, device
def test_config_defaults_to_vmamba_research_model() -> None:
    cfg = load_config(env={})
    assert cfg["model_backend"] == "vmamba"
    spec = cfg["backends"]["vmamba"]
    assert spec["role"] == "research" and spec["model"] == "vmamba_t" and len(spec["runs"]) == 5
    assert cfg["preprocessing"]["input_size"] == 384 and cfg["calibration"]["ensemble"] == "mean_probability"


def test_dev_fallback_only_when_explicitly_selected() -> None:
    cfg = load_config(env={"MODEL_BACKEND": "maxvit_dev"})
    spec = cfg["backends"][cfg["model_backend"]]
    assert spec["role"] == "development_fallback" and spec["label"].startswith("Development fallback")
    assert spec["model"] != "vmamba_t"


@pytest.mark.parametrize("mutate", [
    lambda c: c.update(model_backend="nope"),
    lambda c: c.update(device="tpu"),
    lambda c: c["preprocessing"].update(input_size=224),
    lambda c: c["preprocessing"].update(normalisation="none"),
    lambda c: c["calibration"].update(ensemble="vote"),
    lambda c: c["backends"]["vmamba"].update(runs=[]),
])
def test_config_rejects_departures_from_protocol(mutate) -> None:
    cfg = copy.deepcopy(load_config(env={}))
    mutate(cfg)
    with pytest.raises(ConfigError):
        validate(cfg)


def test_cuda_detection() -> None:
    assert resolve_device("cpu").type == "cpu"
    if torch.cuda.is_available():
        assert resolve_device("auto").type == "cuda"
    else:
        assert resolve_device("auto").type == "cpu"
        with pytest.raises(RuntimeError, match="CUDA is not available"):
            resolve_device("cuda")


def test_make_backend_selects_vmamba_without_loading() -> None:
    b = make_backend(load_config(env={}))
    assert isinstance(b, VMambaBackend) and b.is_research_model and b.label == "VMamba-T"


def test_unavailable_model_is_reported_not_substituted() -> None:
    class Broken(ModelBackend):
        def prepare(self):
            raise RuntimeError("VMamba needs its CUDA extension")

    b = Broken(key="vmamba", label="VMamba-T", role="research", model="vmamba_t", runs=["x"], device=torch.device("cpu"))
    eng = ScreeningEngine(base_cfg(), backend=b, calibration=CAL)
    c = TestClient(create_app(eng, load_in_background=False))
    s = c.get("/api/status").json()
    assert s["state"] == "unavailable" and not s["ready"] and "CUDA extension" in s["message"]
    assert s["label"] == "VMamba-T" and s["architecture"] == "vmamba_t" and s["loaded"] == 0
    r = analyze(c, [("eye.png", fundus(200), "image/png")])
    assert r.status_code == 503 and "CUDA extension" in r.json()["error"]


# ---------------------------------------------------------------- HTTP API
def test_status_and_pages(client) -> None:
    s = client.get("/api/status").json()
    assert s["ready"] and s["backend"] == "vmamba" and s["is_research_model"] and s["threshold"] == 0.5
    assert s["labels"] == [LABEL_POSITIVE, LABEL_NEGATIVE] and s["limits"]["max_batch_files"] == 20
    assert "cuda_available" in s["cuda"]
    home = client.get("/")
    assert home.status_code == 200 and "Fundus AI" in home.text and "AI-assisted glaucoma suspicion screening" in home.text
    assert client.get("/about").status_code == 200
    for old in ("/single", "/batch"):
        r = client.get(old, follow_redirects=False)
        assert r.status_code == 308 and r.headers["location"] == "/"


def test_single_upload_gives_single_analysis(client) -> None:
    r = analyze(client, [("eye.png", fundus(250), "image/png")], {"image_type": "full", "explain": "true"})
    assert r.status_code == 200 and r.json()["mode"] == "single"
    j = wait(client, r.json()["job"])
    assert j["state"] == "done" and j["mode"] == "single" and len(j["rows"]) == 1
    row = j["rows"][0]
    assert row["suspected"] is True and row["width"] == 300 and row["members_used"] == 3 and row["fov_status"] == "ok"
    assert j["detail"]["preview"].startswith("data:image/png;base64,") and j["detail"]["original"].startswith("data:image/")
    # the stand-in network has no Grad-CAM target: reported as unavailable, never faked
    assert j["explain_state"] == "unavailable" and j["detail"]["cam"] is None


def test_multiple_uploads_give_batch_without_labels(client) -> None:
    r = analyze(client, [(f"img{i}.png", fundus(red), "image/png") for i, red in enumerate([250, 10, 200])])
    assert r.json()["mode"] == "batch"
    j = wait(client, r.json()["job"])
    assert j["mode"] == "batch" and j["done"] == 3 and j["explain_state"] == "skipped" and "detail" not in j
    s = j["summary"]
    assert s["n_scored"] == 3 and s["n_suspected"] == 2 and s["labels"] is None and s["mean_prob"] is not None
    d = client.get(f"/api/jobs/{j['id']}/items/1?explain=false").json()
    assert d["row"]["name"] == "img1.png" and d["preview"].startswith("data:image/png")


def test_batch_with_labels_and_csv_export(client) -> None:
    files = [(f"img{i}.png", fundus(red), "image/png") for i, red in enumerate([250, 220, 10, 30, 200])]
    files.append(("notes.txt", b"hello", "text/plain"))
    labels = b"filename,label\nimg0.png,1\nimg1.png,1\nimg2.png,0\nimg3.png,0\nimg4.png,0\n"
    r = analyze(client, files, labels=labels)
    assert r.status_code == 200 and r.json()["accepted"] == 5 and r.json()["skipped"] == 1
    j = wait(client, r.json()["job"])
    assert j["state"] == "done" and j["labels_matched"] == 5 and j["summary"]["labels"]["auc"] is not None
    lines = client.get(f"/api/jobs/{j['id']}/results.csv").text.splitlines()
    assert lines[0].startswith("filename,prediction,probability,threshold,threshold_relation") and len(lines) == 6
    assert "Glaucoma suspected" in lines[1] and ",above," in lines[1] and ",VMamba-T," in lines[1]


def test_crop_image_type_skips_fov_masking(client) -> None:
    j = wait(client, analyze(client, [("disc.png", fundus(250), "image/png")], {"image_type": "crop"}).json()["job"])
    assert j["image_type"] == "crop" and j["rows"][0]["fov_status"] == "not_applicable_crop"


def test_invalid_and_empty_uploads(client) -> None:
    assert client.post("/api/analyze", data={"image_type": "full"}).status_code == 422
    assert analyze(client, [("a.txt", b"x", "text/plain")]).status_code == 422
    assert analyze(client, [("eye.png", fundus(200), "image/png")], {"image_type": "oct"}).status_code == 422
    assert analyze(client, [("big.png", b"0" * (6 * 1024 * 1024), "image/png")]).status_code == 413
    many = [(f"{i}.png", fundus(100, 40), "image/png") for i in range(21)]
    assert analyze(client, many).status_code == 413
    # an unreadable file inside a batch is reported per row and does not stop the job
    j = wait(client, analyze(client, [("ok.png", fundus(200), "image/png"), ("bad.png", b"junk", "image/png")]).json()["job"])
    assert j["state"] == "done" and j["rows"][1]["error"] and j["summary"]["n_errors"] == 1
    assert client.get(f"/api/jobs/{j['id']}/items/1").status_code == 422
    assert client.get("/api/jobs/doesnotexist").status_code == 404


# ---------------------------------------------------------------- VMamba runtime (real architecture, no checkpoints)
def _vmamba_root() -> Path | None:
    try:
        root = Path(load_config(env={})["vmamba"]["source_root"])
    except Exception:  # noqa: BLE001
        return None
    return root if (root / "classification" / "models" / "vmamba.py").exists() else None


@pytest.mark.skipif(_vmamba_root() is None, reason="external VMamba source not present")
def test_vmamba_runtime_builds_the_research_architecture_on_cpu() -> None:
    pytest.importorskip("fvcore")
    pytest.importorskip("einops")
    from src.inference.vmamba_runtime import build_model, load_runtime

    rt = load_runtime(_vmamba_root(), torch.device("cpu"))
    assert rt.reference_ops and rt.describe()["selective_scan"] == "torch_reference"
    assert load_runtime(_vmamba_root(), torch.device("cpu"), "chunked").describe()["selective_scan"] == "torch_chunked"
    rt = load_runtime(_vmamba_root(), torch.device("cpu"), "reference")
    m = build_model(rt, "vmamba_tiny_s1l8").eval()
    assert type(m).__name__ == "VSSM" and sum(p.numel() for p in m.parameters()) == 29_481_602
    with torch.inference_mode():
        out = m(torch.zeros(1, 3, 384, 384))
    assert out.shape == (1, 2) and torch.isfinite(out).all()


@pytest.mark.skipif(not torch.cuda.is_available() or _vmamba_root() is None, reason="needs CUDA and the VMamba source")
def test_vmamba_runtime_uses_cuda_kernels_on_gpu() -> None:
    from src.inference.vmamba_runtime import load_runtime

    rt = load_runtime(_vmamba_root(), torch.device("cuda"))
    assert rt.describe()["selective_scan"] == "cuda_oflex"
