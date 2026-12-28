"""HTTP layer for the screening app. All model logic lives in src/inference; this file only moves data.

One workflow: POST /api/analyze with one or many images. One image -> a detailed analysis (with explanation);
several -> a batch. Jobs run one at a time in a background thread; images stay in memory (never written to disk)
until the server stops.
"""

from __future__ import annotations

import base64
import csv
import io
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.inference.analysis import match_labels, parse_labels, summarise
from src.inference.engine import ScreeningEngine, read_image

STATIC = Path(__file__).resolve().parent / "static"


def data_uri(rgb: np.ndarray, jpeg_quality: int | None = None) -> str:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if jpeg_quality is None:
        ok, buf, mime = *cv2.imencode(".png", bgr), "png"
    else:
        ok, buf, mime = *cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]), "jpeg"
    if not ok:
        raise ValueError("could not encode image")
    return f"data:image/{mime};base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def fit_long_side(rgb: np.ndarray, size: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = size / max(h, w)
    return rgb if s >= 1 else cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def cam_overlay(preview: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """Positive Grad-CAM, min–max normalised for display only, jet colour map at 40 % opacity over the input (the format
    of the paper figures, reports/paper/figures/fig8_gradcam_outcomes.png)."""
    c = cam - cam.min()
    c = c / c.max() if c.max() > 0 else c
    heat = cv2.cvtColor(cv2.applyColorMap((c * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    alpha = 0.4
    return np.clip(preview * (1 - alpha) + heat * alpha, 0, 255).astype(np.uint8)


class Jobs:
    def __init__(self, engine: ScreeningEngine):
        self.engine = engine
        self.jobs: dict[str, dict] = {}
        self.queue: list[str] = []
        self.running: str | None = None
        self.cv = threading.Condition()
        threading.Thread(target=self._worker, daemon=True, name="analysis-worker").start()

    def submit(self, files, image_type, quick, explain, labels, label_problems) -> str:
        jid = uuid.uuid4().hex[:12]
        names = [n for n, _ in files]
        matched = match_labels(names, labels)
        single = len(files) == 1
        self.jobs[jid] = {
            "id": jid, "mode": "single" if single else "batch", "state": "queued", "created": time.time(),
            "started": None, "finished": None, "image_type": image_type, "quick": quick,
            "explain": bool(explain and single), "total": len(files), "done": 0,
            "phase": "queued", "explain_state": "pending" if (explain and single) else "skipped",
            "labels_given": len(labels), "labels_matched": len(matched), "label_problems": label_problems,
            "rows": [], "summary": None, "error": None,
            "_files": files, "_matched": matched, "_details": {},
        }
        with self.cv:
            self.queue.append(jid)
            self.cv.notify()
        return jid

    def _worker(self) -> None:
        while True:
            with self.cv:
                while not self.queue:
                    self.cv.wait()
                jid = self.queue.pop(0)
                self.running = jid
            try:
                self._run(self.jobs[jid])
            finally:
                self.running = None

    def _run(self, job: dict) -> None:
        job["state"], job["started"], job["phase"] = "running", time.time(), "inference"
        try:
            for i, (name, data) in enumerate(job["_files"]):
                row = {"index": i, "name": name, "label": job["_matched"].get(name), "error": None}
                try:
                    img = read_image(data)
                    pred = self.engine.predict(img, image_type=job["image_type"], quick=job["quick"])
                    row.update(width=int(img.shape[1]), height=int(img.shape[0]), prob=pred.prob,
                               prob_raw=pred.prob_raw, members=pred.member_probs, votes=pred.votes,
                               members_used=pred.members_used, spread=pred.spread, suspected=pred.suspected,
                               margin=pred.margin, fov_status=pred.fov_status, seconds=pred.seconds,
                               thumb=data_uri(cv2.resize(pred.preview, (192, 192), interpolation=cv2.INTER_AREA), 82))
                    job["_details"][i] = {"preview": data_uri(pred.preview),
                                          "original": data_uri(fit_long_side(img, 900), 88)}
                except Exception as e:  # noqa: BLE001 - one unreadable file must not stop the job
                    row.update(error=str(e), prob=None, suspected=None, fov_status=None)
                job["rows"].append(row)
                job["done"] += 1
            if job["explain"] and job["rows"][0]["error"] is None:
                job["phase"], job["explain_state"] = "explain", "running"
                self._explain(job, 0)
            job["summary"] = summarise(job["rows"], self.engine.cal.threshold_calibrated)
            job["state"], job["phase"] = "done", "done"
        except Exception as e:  # noqa: BLE001
            job["state"], job["error"] = "failed", str(e)
        finally:
            job["finished"] = time.time()

    def _explain(self, job: dict, i: int) -> None:
        det = job["_details"].setdefault(i, {})
        try:
            name, data = job["_files"][i]
            preview, cam = self.engine.explain(read_image(data), image_type=job["image_type"])
            det["cam"] = data_uri(cam_overlay(preview, cam)) if cam is not None else None
            det["explain_error"] = None if cam is not None else "explanation not available for this model"
            if i == 0 and job["mode"] == "single":
                job["explain_state"] = "done" if cam is not None else "unavailable"
        except Exception as e:  # noqa: BLE001
            det["cam"], det["explain_error"] = None, str(e)
            if job["mode"] == "single":
                job["explain_state"] = "failed"

    def get(self, jid: str) -> dict:
        job = self.jobs.get(jid)
        if job is None:
            raise HTTPException(404, "unknown analysis")
        return job

    def view(self, jid: str) -> dict:
        job = self.get(jid)
        out = {k: v for k, v in job.items() if not k.startswith("_")}
        elapsed = (job["finished"] or time.time()) - job["started"] if job["started"] else 0.0
        rate = elapsed / job["done"] if job["done"] else None
        out["elapsed_s"] = round(elapsed, 1)
        with self.cv:   # analyses run one at a time: how many are ahead of this one
            out["ahead"] = (self.queue.index(jid) + (self.running is not None)) if jid in self.queue else 0
        out["eta_s"] = round(rate * (job["total"] - job["done"]), 1) if rate and job["phase"] == "inference" else None
        if job["mode"] == "single" and job["state"] == "done":
            out["detail"] = {k: v for k, v in job["_details"].get(0, {}).items()}
        if job["state"] != "done":
            out["rows"] = []
        return out

    def detail(self, jid: str, i: int, explain: bool) -> dict:
        job = self.get(jid)
        if job["state"] != "done" or not (0 <= i < len(job["rows"])):
            raise HTTPException(404, "no such image in this analysis")
        if job["rows"][i]["error"]:
            raise HTTPException(422, job["rows"][i]["error"])
        det = job["_details"].setdefault(i, {})
        if explain and "cam" not in det:
            self._explain(job, i)   # the engine's own lock serialises this with any running analysis
        return {"row": job["rows"][i], **det}


def create_app(engine: ScreeningEngine | None = None, load_in_background: bool = True) -> FastAPI:
    engine = engine or ScreeningEngine()
    if engine.state == "idle":
        if load_in_background:
            threading.Thread(target=engine.load, daemon=True, name="model-loader").start()
        else:
            engine.load()
    limits = engine.cfg.get("limits", {})
    max_bytes = int(limits.get("max_file_mb", 40)) * 1024 * 1024
    max_files = int(limits.get("max_batch_files", 500))
    exts = tuple(x.lower() for x in limits.get("allowed_extensions", [".jpg", ".jpeg", ".png"]))
    jobs = Jobs(engine)
    app = FastAPI(title="Fundus AI — glaucoma suspicion screening (research)", docs_url=None, redoc_url=None)

    async def read_upload(f: UploadFile) -> bytes:
        data = await f.read()
        if len(data) > max_bytes:
            raise HTTPException(413, f"{f.filename}: larger than {max_bytes // (1024 * 1024)} MB")
        return data

    @app.get("/api/status")
    def status() -> dict:
        return {**engine.status(), "limits": {"max_file_mb": max_bytes // (1024 * 1024), "max_batch_files": max_files,
                                              "extensions": list(exts)}}

    @app.post("/api/analyze")
    async def analyze(files: list[UploadFile] = File(default=[]), image_type: str = Form("full"),
                      quick: bool = Form(False), explain: bool = Form(True),
                      labels: UploadFile | None = File(None)) -> dict:
        if not engine.ready:
            raise HTTPException(503, engine.message or "the screening model is not ready")
        if image_type not in ("full", "crop"):
            raise HTTPException(422, "image_type must be 'full' or 'crop'")
        imgs = [f for f in files if f.filename and f.filename.lower().endswith(exts)]
        if not imgs:
            raise HTTPException(422, "no supported images were uploaded (" + ", ".join(e.lstrip('.').upper() for e in exts) + ")")
        if len(imgs) > max_files:
            raise HTTPException(413, f"at most {max_files} images per analysis")
        payload = [(f.filename, await read_upload(f)) for f in imgs]
        lab, problems = ({}, [])
        if labels is not None and labels.filename:
            lab, problems = parse_labels(await labels.read())
        jid = jobs.submit(payload, image_type, quick, explain, lab, problems)
        return {"job": jid, "mode": "single" if len(payload) == 1 else "batch", "accepted": len(payload),
                "skipped": len(files) - len(imgs)}

    @app.get("/api/jobs/{jid}")
    def job(jid: str) -> dict:
        return jobs.view(jid)

    @app.get("/api/jobs/{jid}/items/{i}")
    def item(jid: str, i: int, explain: bool = True) -> dict:
        return jobs.detail(jid, i, explain)

    @app.get("/api/jobs/{jid}/results.csv")
    def job_csv(jid: str):
        view = jobs.view(jid)
        if view["state"] != "done":
            raise HTTPException(409, "analysis not finished")
        t = engine.cal.threshold_calibrated
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["filename", "prediction", "probability", "threshold", "threshold_relation", "logit_margin",
                    "models_suspected", "models_total", "model_sd", "field_of_view", "image_type", "model",
                    "label", "error"])
        for r in view["rows"]:
            ok = r.get("error") is None
            w.writerow([r["name"], (("Glaucoma suspected" if r["suspected"] else "Glaucoma not suspected") if ok else ""),
                        f"{r['prob']:.4f}" if ok else "", f"{t:.4f}",
                        ("above" if r["suspected"] else "below") if ok else "", f"{r['margin']:.3f}" if ok else "",
                        r.get("votes", "") if ok else "", r.get("members_used", "") if ok else "",
                        f"{r['spread']:.4f}" if ok else "", r.get("fov_status") or "", view["image_type"],
                        engine.backend.label, "" if r.get("label") is None else r["label"], r.get("error") or ""])
        return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                                 headers={"Content-Disposition": f'attachment; filename="screening_{jid}.csv"'})

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/about", include_in_schema=False)
    def about() -> FileResponse:
        return FileResponse(STATIC / "about.html")

    for old in ("/single", "/batch"):  # former separate workflows now live on the main screen
        app.add_api_route(old, lambda: RedirectResponse("/", status_code=308), methods=["GET"], include_in_schema=False)

    @app.exception_handler(HTTPException)
    async def http_error(_, exc: HTTPException) -> JSONResponse:
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    app.state.engine, app.state.jobs = engine, jobs
    return app
