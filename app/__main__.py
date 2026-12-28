"""Launch the screening app:  python -m app [--port 8000] [--backend vmamba|maxvit_dev] [--device auto|cuda|cpu]"""

from __future__ import annotations

import argparse
import logging
import os
import webbrowser


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 keeps the app private to this computer")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--backend", choices=["vmamba", "maxvit_dev"], default=None,
                    help="model backend (default from configs/app.yaml / MODEL_BACKEND: vmamba)")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None,
                    help="inference device (default from configs/app.yaml / MODEL_DEVICE: auto)")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    if a.backend:
        os.environ["MODEL_BACKEND"] = a.backend
    if a.device:
        os.environ["MODEL_DEVICE"] = a.device
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

    import uvicorn

    from app.server import create_app
    from src.inference.engine import ScreeningEngine

    engine = ScreeningEngine()
    b = engine.backend
    role = "research model" if b.is_research_model else "DEVELOPMENT FALLBACK (not the research model)"
    print(f"Backend: {b.label} [{role}] · device {b.device.type} · {len(b.runs)} checkpoints")
    app = create_app(engine)
    url = f"http://{a.host}:{a.port}/"
    print(f"Fundus AI: {url}  (model loads in the background; Ctrl+C to stop)")
    if not a.no_browser:
        webbrowser.open(url)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
