# Fundus AI — local glaucoma suspicion screening app

A local web app that runs the project's **final research model** — a 5-checkpoint VMamba-T ensemble trained on
Chaksu — on colour fundus photographs. Upload one image for a detailed analysis, or many for a batch dashboard.

> **Research screening tool — not a clinical diagnosis.** This is a student research prototype. It has not been
> validated for clinical use and must not be used to make decisions about anyone's eye care.

---

## 1. Installation

From the repository root, in the project virtual environment (`.venv`, Python 3.10+):

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt        # project requirements (timm, opencv, …); install torch/torchvision separately
.venv\Scripts\python.exe -m pip install -r app\requirements.txt    # fastapi, uvicorn, python-multipart, httpx, fvcore, einops
```

You also need two things that are **not** in the repository:

| What | Default location (`configs/app.yaml`) | Override |
|---|---|---|
| VMamba source tree (MzeroMiko/VMamba @ `2ed52ead…`, from the mamba-wheels build) | `external/VMamba` | `VMAMBA_ROOT` |
| Frozen run folders (`best.pt` + `COMPLETE.json`) | `artifacts/checkpoints/runs` | `GLAUCOMA_CHECKPOINT_ROOT` |

The checkpoints are hash-verified against `COMPLETE.json` at start-up and loaded with `strict=True`.

## 2. GPU / CUDA requirements

| Setup | What runs |
|---|---|
| NVIDIA GPU + CUDA build of PyTorch + VMamba's `selective_scan_cuda_oflex` extension (+ Triton) | VMamba with its CUDA kernels, fp16 autocast — the same configuration as the research runs. ≈ 0.1 s per image. |
| No GPU (CPU-only PyTorch) | VMamba with PyTorch operators (see §4), fp32. ≈ 3 s per image for the 5-checkpoint ensemble with the default chunked scan (≈ 12 s with VMamba's reference scan). |

Install the CUDA extension from the project's prebuilt wheels (the same private wheels used on Kaggle); do not compile it
inside the app. Check what is detected with `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"`
or on the app's **About & model → Diagnostics** panel.

## 3. VMamba setup

1. Put the VMamba source tree somewhere and point `vmamba.source_root` (or `VMAMBA_ROOT`) at it. The folder must contain
   `classification/models/vmamba.py`.
2. Install `fvcore` and `einops` (in `app/requirements.txt`).
3. Optional, GPU only: install the `selective_scan_cuda_oflex` wheel and `triton`.

The app builds the network with the upstream constructor `vmamba_tiny_s1l8` (29,481,602 parameters) and the project's
2-class head — exactly as in training. Nothing in the architecture or weights is changed.

## 4. CPU limitations — what the CPU path is and is not

VMamba's two custom operations each ship with a pure-PyTorch reference implementation in the upstream source:

* selective scan: `csms6s.selective_scan_torch` (used automatically when the CUDA extension is absent);
* cross-scan / cross-merge: `csm_triton.CrossScanF` / `CrossMergeF` (the Triton kernels only run on CUDA).

On CPU the app uses these operators. Profiling showed the reference selective scan is ~88 % of a CPU forward pass:
it runs one Python step per token (9,216 steps per scan at stage 1). `vmamba.cpu_scan: chunked` (default) computes the
**same recurrence** in chunks (`src/inference/fast_scan.py`; ~T + L/T steps instead of L), about 4× faster. Only the
floating-point rounding order differs; a test checks it against a token-by-token loop, and the verification below
checks it against the saved GPU predictions. Set `cpu_scan: reference` to use VMamba's own function.

Two upstream packaging problems that stopped them from loading on a
machine without Triton/CUDA are handled in `src/inference/vmamba_runtime.py` without editing the upstream files.

This is a legitimate execution of the same model, but not a bit-identical one: the research evaluation ran in fp16 on
GPU kernels, the CPU path runs in fp32. `scripts/verify_vmamba_cpu.py` measures the difference on the 201 Chaksu
**validation** images (no test data) against the saved GPU predictions and writes
`reports/app/vmamba_cpu_equivalence_<torch_chunked|torch_reference>.json` (`--scan chunked|reference`); the report for
the scan in use is shown under **About & model → Diagnostics**.

If you want to refuse the CPU path, set `vmamba.allow_reference_ops: false`. The app then reports
*"CUDA kernels are required"* and does not analyze images. It never switches to another model on its own.

## 5. Running

```powershell
.venv\Scripts\python.exe -m app                      # VMamba, device auto; opens http://127.0.0.1:8000
.venv\Scripts\python.exe -m app --device cpu         # force CPU
.venv\Scripts\python.exe -m app --device cuda        # require CUDA (fails clearly if absent)
.venv\Scripts\python.exe -m app --backend maxvit_dev # DEVELOPMENT FALLBACK: MaxViT-T (explicit opt-in only)
.venv\Scripts\python.exe -m app --port 8080 --no-browser
```

or double-click `app\run_app.bat`. The console logs what was loaded, for example:

```
Loaded model: VSSM | checkpoint: baseline_vmamba_t_chaksu_lr0.0001_s20261101 | device: cpu | parameters: 29481602
Backend: VMamba-T [research model] · cpu · 5 checkpoints
```

Loading the five checkpoints takes about a minute on CPU; the screen shows each loading step and only enables
**Analyze** once the model is actually ready. The server listens on `127.0.0.1` only; images stay in memory and are
never written to disk.

## 6. Configuration (`configs/app.yaml`)

| Key | Meaning | Env override |
|---|---|---|
| `model_backend` | `vmamba` (default, research model) or `maxvit_dev` (development fallback) | `MODEL_BACKEND` |
| `device` | `auto`, `cuda` or `cpu` | `MODEL_DEVICE` |
| `vmamba.source_root`, `.constructor`, `.allow_reference_ops`, `.cpu_scan` | VMamba source, constructor, CPU operator policy, CPU scan (`chunked` / `reference`) | `VMAMBA_ROOT` |
| `checkpoint_root`, `verify_checkpoint_hashes` | frozen run folders; SHA-256 check against `COMPLETE.json` | `GLAUCOMA_CHECKPOINT_ROOT` |
| `backends.<name>.runs` | the 5 ensemble members (from `configs/final_model.yaml`) | — |
| `calibration.source` | where threshold and temperature are read (`reports/checkpoint3/metrics.json`) | — |
| `preprocessing` | must be 384 px, ImageNet normalisation (refused otherwise) | — |
| `explainability` | Grad-CAM, ensemble member used | — |
| `limits` | max file size, max files per analysis, allowed extensions | — |

The threshold (raw 0.3999, displayed 44.3 % after temperature scaling with T = 1.7843) and temperature are **not typed in
the config**: they are read from the research results, where they were fitted on Chaksu validation only. Changing
preprocessing, the ensemble rule or the input size is rejected at start-up.

## 7. Workflows

**One image → single-image analysis.** Verdict (*Glaucoma suspected / Glaucoma not suspected*), probability, decision
threshold, a sentence saying whether the probability is above or below the threshold, ensemble agreement (k / 5
checkpoints, with each checkpoint's probability on request), and **Model attention**: original photograph, the 384 × 384
model input, and the Grad-CAM map.

**Several images (or a folder) → batch dashboard.** Images analyzed, suspected, not suspected, mean probability; a
probability histogram and a ranked chart; a sortable, searchable table with filters (All, Suspected, Not suspected,
High probability ≥ 75 %, Near threshold, High model disagreement), and an example-image grid (highest- and
lowest-probability images). Click a row or an example for the full single-image analysis and an on-demand attention
map. **Export results CSV** downloads the table. Charts use the colours of the paper figures (`reports/paper/`):
blue = not suspected / normal, orange = suspected / glaucoma, green = temperature-scaled; confusion matrices in
viridis; Grad-CAM in jet.

**Image type.** Choose *Whole retina* (field-of-view masking applied) or *Optic-disc crop* (no masking). Crop results
carry a warning: performance on crops was lower in the research evaluation.

**Quick mode** (Advanced) uses one checkpoint instead of five; results are approximate because the threshold was set for
the ensemble.

## 8. Labels CSV format (optional, batch evaluation)

```csv
filename,label
img_001.png,1
img_002.png,0
```

`label`: `1` / `glaucoma` = glaucoma, `0` / `normal` = normal. File names are matched case-insensitively, ignoring
folders. With labels, the batch dashboard adds an **Evaluation** section (AUC, sensitivity/specificity, confusion matrix,
ROC, a reliability diagram of raw vs temperature-scaled probabilities, referral curve). The threshold is never adjusted to these labels. Metrics on a small batch are very
uncertain.

## 9. Troubleshooting

| Message / symptom | Cause and fix |
|---|---|
| *VMamba-T is not available on this machine* + reason | Read the reason on the screen / in the console: missing source tree (`VMAMBA_ROOT`), missing `fvcore` / `einops`, or `allow_reference_ops: false` without CUDA. |
| `checkpoint not found` / hash mismatch | `GLAUCOMA_CHECKPOINT_ROOT` points to the wrong folder, or a `best.pt` was altered. |
| `device: cuda was requested but CUDA is not available` | CPU-only PyTorch or no NVIDIA GPU. Use `--device auto` / `cpu`. |
| Analysis is slow | Expected on CPU (≈ 3 s per image; ≈ 12 s with `cpu_scan: reference`). Use a GPU, or Quick mode for a rough pass. |
| *Retinal field not found — whole image used* | Unusual photograph or actually a disc crop; choose *Optic-disc crop* if so. |
| Port already in use | `--port 8080`. |

## 10. Tests

```powershell
.venv\Scripts\python.exe -m pytest tests/test_app.py -q
```

The engine and API tests use a tiny stand-in network (no checkpoints needed). The VMamba runtime test builds the real
architecture on CPU and skips if the VMamba source is absent; the CUDA-kernel test skips without a GPU.

## Code layout

```
src/inference/   config.py (app.yaml + validation) · backends.py (VMamba / development fallback, device)
                 vmamba_runtime.py (VMamba import, CPU operators) · fast_scan.py (chunked CPU scan) · engine.py (preprocess → ensemble →
                 threshold → Grad-CAM) · analysis.py (batch summary, label metrics)
app/             server.py (HTTP API, background jobs) · __main__.py (launcher) · static/ (UI)
scripts/verify_vmamba_cpu.py   CPU vs saved GPU predictions on Chaksu validation
```

## Disclaimer

Fundus AI estimates the probability of *expert-majority glaucoma suspicion* as defined in the Chaksu dataset. It is not
a diagnosis, has not been clinically validated, and performs worse on images unlike its training data (other cameras,
populations, and especially optic-disc crops). Grad-CAM maps are post-hoc visual aids, not clinical segmentations.

## Paper figures

`scripts/make_paper_figures.py` regenerates the draft-format figures and tables from saved results into `reports/paper/` (see its README).
