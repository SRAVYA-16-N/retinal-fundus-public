# Retinal Fundus Project

Research code for classifying glaucoma suspicion in retinal fundus photographs. The selected model is a global-only VMamba-T five-seed ensemble. A gated dual-view model and CNN/ViT comparators were also evaluated.

**Research prototype only. Not clinically validated; do not use it to make eye-care decisions.**

## Source release

This branch contains source code, synthetic tests, portable example configuration, and aggregate evaluation results. Datasets, patient-level manifests, image examples, notebooks, internal review material, and model weights are omitted. See PUBLIC_RELEASE.md for the exact exclusion list and limitations.

## Setup

Use Python 3.10 or later in a virtual environment. Install a suitable PyTorch and torchvision build for your CPU/CUDA environment separately, then run:

```sh
python -m pip install -r requirements.txt
python -m pip install -r app/requirements.txt
python -m app --no-browser
```

The app also requires the upstream VMamba source and trusted trained checkpoints, which are not distributed here. Set VMAMBA_ROOT and GLAUCOMA_CHECKPOINT_ROOT to your own locations; see app/README.md. The example paths in configs/app.yaml and configs/data.yaml must be configured for your environment. Kaggle dataset-owner paths are placeholders.

## Results and limitations

The selected model was evaluated on Chaksu, PAPILA, ACRIMA, and RIM-ONE DL. ORIGA and REFUGE2 were excluded because their labels remain unverified. Aggregate results are in reports/checkpoint3/final_results_summary.md and metrics.json. Cross-dataset performance is substantially lower than the Chaksu result. Explanations are post-hoc visual aids, not evidence of clinical reasoning.

## Validation and reproducibility

Run tests with `python -m pytest`. Some tests and reporting scripts require excluded private artifacts or notebooks and cannot run from this source-only branch. Historical protocol hashes refer to the original private artifacts; portable configuration does not reproduce those hashes. Do not present this branch as a complete reproduction package.

Dataset access and redistribution remain subject to each original provider's terms. This release does not grant rights to third-party datasets, VMamba, or checkpoints. No code license has been selected yet.
