# Checkpoint 3 results summary (generated from metrics.json)

Final model A0 (global-only VMamba-T, 5-seed ensemble) was fixed on validation in Checkpoint 2; the gated dual-view model (A3) was implemented and evaluated but did not meet the pre-declared selection criterion. Two of the six planned datasets (ORIGA, REFUGE2) remain ineligible (labels unverified), so results cover four datasets.

| Test partition | A0 ensemble AUC [95 % CI] | MaxViT-T ensemble AUC [95 % CI] | In-domain VMamba-T AUC |
|---|---|---|---|
| Chaksu (in-domain) | 0.927 [0.887, 0.960] | 0.915 [0.875, 0.950] | 0.927 |
| PAPILA (zero-shot) | 0.760 [0.564, 0.926] | 0.818 [0.634, 0.956] | 0.878 |
| ACRIMA (zero-shot) | 0.628 [0.522, 0.733] | 0.588 [0.476, 0.693] | 0.999 |
| RIM-ONE-DL (zero-shot) | 0.592 [0.461, 0.720] | 0.654 [0.525, 0.769] | 0.939 |

- Title rule (plan, D6): keep 'Confidence-Aware' = False; keep 'Explainable' = False (see title_decision.md).
- Confirmed results: Chaksu test (Checkpoint 2), external zero-shot and in-domain test partitions, calibration on Chaksu-validation temperatures, Grad-CAM metrics. Exploratory: per-camera and small-subgroup figures, A3 validation gates. Deferred: A3 Grad-CAM, exact MAC accounting, ORIGA/REFUGE2.
- Limitations: endpoint differences between datasets; crop datasets change the field of view; ViT-S/16 uses ImageNet-21k pretraining; only PAPILA has verified patient identity; near-duplicate detection is not exhaustive; FOV masking is not complete de-identification; saliency alignment is an anatomical association, not clinical reasoning; Chaksu test data were accessed in Checkpoint 2, so they are not an untouched test set.
