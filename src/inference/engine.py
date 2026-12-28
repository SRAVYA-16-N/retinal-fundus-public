"""Screening engine: research preprocessing -> ensemble -> calibrated probability -> decision (+ Grad-CAM).

Nothing is fitted here. Each image goes through the evaluation transform (`resize_stage` + `normalise`, 384 px,
ImageNet normalisation), every ensemble member gives softmax[1], the members are averaged (protocol ensemble) and the
average is compared with the ensemble's Chaksu-validation Youden threshold. The probability shown to users is
temperature-scaled with the Chaksu-validation temperature; scaling is monotone and the threshold is mapped with it, so
the decision is identical to the uncalibrated one. The positive class is expert-majority glaucoma *suspicion*.
"""

from __future__ import annotations

import io
import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.inference.backends import ModelBackend, cuda_report, make_backend
from src.inference.config import REPO, load_config

log = logging.getLogger("fundus.inference")

LABEL_POSITIVE = "Glaucoma suspected"
LABEL_NEGATIVE = "Glaucoma not suspected"
ENDPOINT = "Expert-majority glaucoma suspicion on a colour fundus photograph (Chaksu reference standard)"
def equivalence_report_path(selective_scan: str) -> Path:
    """CPU-vs-saved-GPU check for one selective-scan implementation (scripts/verify_vmamba_cpu.py)."""
    return REPO / "reports" / "app" / f"vmamba_cpu_equivalence_{selective_scan}.json"


def read_image(data: bytes) -> np.ndarray:
    """Decode to H×W×3 uint8 RGB exactly as the dataset loader does (PIL, convert('RGB'))."""
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(data)) as im:
            return np.asarray(im.convert("RGB"))
    except (UnidentifiedImageError, OSError) as e:
        raise ValueError("not a readable image file") from e


def _logit(p: float) -> float:
    p = min(max(p, 1e-7), 1 - 1e-7)
    return float(np.log(p / (1 - p)))


def calibrate(p: float, temperature: float) -> float:
    return float(1.0 / (1.0 + np.exp(-_logit(p) / temperature)))


@dataclass(frozen=True)
class Calibration:
    threshold: float              # ensemble Youden threshold, raw probability scale (Chaksu validation)
    temperature: float            # ensemble temperature (Chaksu validation)
    threshold_calibrated: float   # the same threshold on the displayed (calibrated) scale
    source: str


def load_calibration(cfg: dict, key: str) -> tuple[Calibration, dict]:
    path = REPO / cfg["calibration"]["source"]
    m = json.loads(path.read_text(encoding="utf-8"))
    c = m["calibration"][key]
    cal = Calibration(threshold=float(c["threshold"]), temperature=float(c["fit"]["temperature"]),
                      threshold_calibrated=float(c["threshold_calibrated"]), source=cfg["calibration"]["source"])
    perf = {}
    for target, block in m.get("evaluations", {}).get(key, {}).get("chaksu", {}).items():
        e = block["ensemble"]
        perf[target] = {"auc": e["roc_auc"], "ci": [e["roc_auc_ci"]["ci_low"], e["roc_auc_ci"]["ci_high"]],
                        "n": e["n"], "positives": e["positives"],
                        "sensitivity": e.get("sensitivity"), "specificity": e.get("specificity")}
    return cal, perf


@dataclass
class Prediction:
    prob: float                   # calibrated ensemble probability (displayed)
    prob_raw: float               # uncalibrated ensemble mean (protocol output)
    member_probs: list[float]     # calibrated per-member probabilities
    member_probs_raw: list[float]
    votes: int                    # members whose own probability is on the suspected side of the threshold
    spread: float                 # SD of the raw member probabilities
    suspected: bool
    margin: float                 # |logit(p) - logit(t)| on the raw scale
    fov_status: str
    members_used: int
    seconds: float
    preview: np.ndarray | None = None
    cam: np.ndarray | None = None

    @property
    def label(self) -> str:
        return LABEL_POSITIVE if self.suspected else LABEL_NEGATIVE


class ScreeningEngine:
    """Owns one backend's ensemble. `predict` is serialised by a lock (one inference at a time)."""

    STAGES = ("Initialising model runtime", "Loading ensemble checkpoints", "Preparing inference engine")

    def __init__(self, cfg: dict | None = None, *, backend: ModelBackend | None = None,
                 members: list[torch.nn.Module] | None = None, calibration: Calibration | None = None,
                 performance: dict | None = None):
        self.cfg = cfg or load_config()
        self.backend = backend or make_backend(self.cfg)
        bspec = self.cfg["backends"][self.backend.key] if self.backend.key in self.cfg.get("backends", {}) else {}
        if calibration is None:
            calibration, performance = load_calibration(self.cfg, bspec["calibration_key"])
        self.cal, self.performance = calibration, performance or {}
        self.lock = threading.Lock()
        self.members: list[torch.nn.Module] = list(members or [])
        self.member_info: list[dict] = []
        self.state = "ready" if members else "idle"   # idle | loading | ready | unavailable | error
        self.stage = len(self.STAGES) if members else 0
        self.message: str | None = None
        self.load_seconds: float | None = None

    # ------------------------------------------------------------------ loading
    def load(self) -> None:
        from src.predict import verify_run

        t0 = time.time()
        self.state, self.stage = "loading", 1
        try:
            self.backend.prepare()
        except Exception as e:  # noqa: BLE001 - reported verbatim, never replaced by another model
            self.state, self.message = "unavailable", f"{e}"
            log.warning("model unavailable: %s", e)
            return
        try:
            self.stage = 2
            root = Path(self.cfg["checkpoint_root"])
            for run in self.backend.runs:
                d = root / run
                if not (d / "best.pt").exists():
                    raise FileNotFoundError(f"checkpoint not found: {d / 'best.pt'}")
                done = verify_run(d) if self.cfg.get("verify_checkpoint_hashes", True) else {}
                model = self.backend.build()
                ck = torch.load(d / "best.pt", map_location="cpu", weights_only=False)
                if ck.get("config", {}).get("model") not in (None, self.backend.model):
                    raise RuntimeError(f"{run}: checkpoint was trained as {ck['config']['model']}, not {self.backend.model}")
                model.load_state_dict(ck["model"], strict=True)
                model = model.to(self.backend.device).eval()
                info = {"run": run, "seed": ck.get("config", {}).get("seed"), "epoch": ck.get("epoch"),
                        "class": f"{type(model).__module__}.{type(model).__name__}",
                        "parameters": int(sum(p.numel() for p in model.parameters())),
                        "sha256": (done.get("artifacts_sha256", {}) or {}).get("best.pt")}
                log.info("Loaded model: %s | checkpoint: %s | device: %s | parameters: %s",
                         info["class"], run, self.backend.device, info["parameters"])
                self.members.append(model)
                self.member_info.append(info)
            self.stage = 3
            with torch.inference_mode(), self.backend.autocast():   # warm-up: first call allocates kernels/caches
                self.members[0](torch.zeros(1, 3, 384, 384, device=self.backend.device))
            self.state, self.load_seconds = "ready", round(time.time() - t0, 1)
        except Exception as e:  # noqa: BLE001
            self.state, self.message = "error", f"{type(e).__name__}: {e}"
            log.exception("model load failed")

    @property
    def ready(self) -> bool:
        return self.state == "ready"

    # ------------------------------------------------------------------ status
    def status(self) -> dict:
        b = self.backend
        eq = None
        scan = (b.runtime or {}).get("selective_scan")
        if b.model == "vmamba_t" and scan and scan != "cuda_oflex" and equivalence_report_path(scan).exists():
            eq = json.loads(equivalence_report_path(scan).read_text(encoding="utf-8"))
        return {
            "state": self.state, "ready": self.ready, "message": self.message,
            "stage": self.stage, "stages": list(self.STAGES), "load_seconds": self.load_seconds,
            "backend": b.key, "label": b.label, "role": b.role, "is_research_model": b.is_research_model,
            "architecture": b.model, "device": b.device.type, "runtime": b.runtime,
            "members": len(b.runs), "loaded": len(self.members), "member_info": self.member_info,
            "threshold": self.cal.threshold_calibrated, "threshold_raw": self.cal.threshold,
            "temperature": self.cal.temperature, "calibration_source": self.cal.source,
            "endpoint": ENDPOINT, "labels": [LABEL_POSITIVE, LABEL_NEGATIVE],
            "performance": self.performance, "cuda": cuda_report(), "cpu_equivalence": eq,
            "explainability": self.cfg.get("explainability", {}),
        }

    # ------------------------------------------------------------------ inference
    def _preprocess(self, image: np.ndarray, image_type: str):
        from src.data.transforms import normalise, resize_stage

        on_fail = self.cfg.get("preprocessing", {}).get("on_fov_failure", "fallback")
        img, _, g = resize_stage(image, fov_type=image_type, on_fov_failure=on_fail)
        return img, torch.from_numpy(normalise(img))[None], g.fov_status

    def predict(self, image: np.ndarray, *, image_type: str = "full", quick: bool = False,
                explain: bool = False) -> Prediction:
        if not self.ready:
            raise RuntimeError(self.message or f"model is not ready ({self.state})")
        if image_type not in ("full", "crop"):
            raise ValueError("image_type must be 'full' or 'crop'")
        t0 = time.time()
        img, x, fov_status = self._preprocess(image, image_type)
        members = self.members[:1] if quick else self.members
        with self.lock:
            x = x.to(self.backend.device)
            raw = []
            with torch.inference_mode(), self.backend.autocast():
                for m in members:
                    raw.append(float(torch.softmax(m(x).float(), dim=1)[0, 1]))
            cam = self._cam(members[0], x) if explain else None
        p_raw = float(np.mean(raw))
        t, T = self.cal.threshold, self.cal.temperature
        return Prediction(prob=calibrate(p_raw, T), prob_raw=p_raw, member_probs=[calibrate(p, T) for p in raw],
                          member_probs_raw=raw, votes=int(sum(p >= t for p in raw)),
                          spread=float(np.std(raw, ddof=1)) if len(raw) > 1 else 0.0, suspected=p_raw >= t,
                          margin=abs(_logit(p_raw) - _logit(t)), fov_status=fov_status, members_used=len(members),
                          seconds=round(time.time() - t0, 2), preview=img, cam=cam)

    def explain(self, image: np.ndarray, *, image_type: str = "full") -> tuple[np.ndarray, np.ndarray | None]:
        """(384×384 model input, Grad-CAM map of the configured member) without re-running the full ensemble."""
        if not self.ready:
            raise RuntimeError(self.message or f"model is not ready ({self.state})")
        img, x, _ = self._preprocess(image, image_type)
        k = int(self.cfg.get("explainability", {}).get("member_index", 0))
        with self.lock:
            cam = self._cam(self.members[min(k, len(self.members) - 1)], x.to(self.backend.device))
        return img, cam

    def _cam(self, model: torch.nn.Module, x: torch.Tensor) -> np.ndarray | None:
        """Grad-CAM of the glaucoma logit at the predeclared target layer (src/xai/gradcam.py), fp32."""
        from src.xai.gradcam import GradCAM, target_module

        try:
            g = GradCAM(model, target_module(model, self.backend.model))
        except (ValueError, AttributeError):
            return None
        try:
            return g(x.clone())["cam"][0].float().cpu().numpy()
        finally:
            g.close()
