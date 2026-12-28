"""Explainability audit for the final model (VMamba-T, A0 seed 1): bug or genuine finding? VALIDATION ONLY.

    python scripts/xai_audit.py --checkpoints <frozen runs with best.pt> [--out reports/xai_audit] [--parts ...]

Reads Chaksu *validation* images with their OD/OC masks only (FundusDataset split="val"); no test image or test
prediction is read, nothing is trained or fitted, configs are not changed. VMamba-T runs on CPU with the chunked
selective scan (src/inference/fast_scan.py; same recurrence as VMamba's reference, checked in part `scancheck`).

Parts
  mapping    the masks and the CAM share the 384 model-input frame (dataset geometry); disc brightness check
  overlays   10 validation images per model: input + Grad-CAM (pre-declared target) + OD/OC outlines
  sweep      Grad-CAM at the declared target (layers[-1], before classifier.norm), after classifier.norm, and at
             stage 3; enrichment / pointing per layer; transposed and flipped maps; agreement with VMamba's exact
             per-position logit contribution (head weights . classifier.norm output)
  random     model-randomisation test (Adebayo et al.): randomly initialised VMamba-T vs trained
  deletion   occlude the top-CAM cells, the optic disc, or random cells of equal area; change in glaucoma log-odds
  attr       occlusion sensitivity and Integrated Gradients vs Grad-CAM on the same images
  scancheck  Grad-CAM with the chunked vs VMamba's reference selective scan on one image
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

SEED = 20261024
VM_RUN = "baseline_vmamba_t_chaksu_lr0.0001_s20261101"   # A0 seed 1 (the run used for every Checkpoint 3 Grad-CAM)
BASELINE_RUNS = {
    "resnet50": "baseline_resnet50_chaksu_lr0.0001_s20261101",
    "convnext_t": "baseline_convnext_t_chaksu_lr0.0003_s20261101",
    "vit_s16": "baseline_vit_s16_chaksu_lr0.0001_s20261101",
    "maxvit_t": "baseline_maxvit_t_chaksu_lr0.0001_s20261101",
    "mambaout_t": "baseline_mambaout_t_chaksu_lr0.0001_s20261101",
}
LABEL = {"resnet50": "ResNet-50", "convnext_t": "ConvNeXt-T", "vit_s16": "ViT-S/16", "maxvit_t": "MaxViT-T",
         "mambaout_t": "MambaOut-T", "vmamba_t": "VMamba-T (declared target)", "vmamba_t_post": "VMamba-T (after classifier.norm)"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- data (validation only)
def load_val(profile):
    from src.data.datasets import FundusDataset, read_manifest
    from src.data.paths import load_data_roots

    ds = FundusDataset(read_manifest(), split="val", datasets=["chaksu"], roots=load_data_roots(profile), load_masks=True)
    assert set(ds.rows.split) == {"val"}, "audit must only read validation rows"
    items = []
    for i in range(len(ds)):
        it = ds[i]
        if not (it["mask_present"]["od"] and it["mask_present"]["oc"]):
            raise ValueError(f"{it['node_id']}: validation OD/OC mask missing")
        items.append({"node_id": it["node_id"], "label": int(it["label"]), "x": torch.as_tensor(it["image"]),
                      "od": it["masks"]["od"] > 0, "oc": it["masks"]["oc"] > 0, "geometry": it["geometry"]})
    return items


def rgb(x):
    from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD

    return np.clip((x.numpy() * IMAGENET_STD[:, None, None] + IMAGENET_MEAN[:, None, None]).transpose(1, 2, 0), 0, 1)


# ----------------------------------------------------------------------------- models
def load_vmamba(ckpt_root: Path, scan: str = "chunked", trained: bool = True, seed: int = 0):
    from src.inference.config import load_config
    from src.inference.vmamba_runtime import build_model, load_runtime
    from src.predict import verify_run

    cfg = load_config(env={})
    rt = load_runtime(cfg["vmamba"]["source_root"], torch.device("cpu"), scan)
    torch.manual_seed(seed)
    m = build_model(rt)
    if trained:
        verify_run(ckpt_root / VM_RUN)
        ck = torch.load(ckpt_root / VM_RUN / "best.pt", map_location="cpu", weights_only=False)
        m.load_state_dict(ck["model"], strict=True)
    return m.eval()


def load_baseline(ckpt_root: Path, name: str):
    from src.models.backbones import build_backbone
    from src.predict import verify_run

    run = ckpt_root / BASELINE_RUNS[name]
    verify_run(run)
    m = build_backbone(name, num_classes=2, pretrained=False)
    m.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=False)["model"], strict=True)
    return m.eval()


def vm_targets(m):
    """name -> (module, channel width). layers[-1] is the pre-declared target (src/xai/gradcam.py)."""
    return {"declared_stage4_pre_norm": (m.layers[-1], 768), "stage4_post_norm": (m.classifier.norm, 768),
            "stage3": (m.layers[-2].blocks, 384)}


def multi_cam(model, x, targets: dict) -> dict:
    """Grad-CAM of the glaucoma logit at several modules from ONE forward/backward (same maths as src/xai/gradcam)."""
    from src.xai.gradcam import to_nchw

    acts, hooks = {}, []
    for name, (mod, _w) in targets.items():
        def hook(_m, _i, out, name=name):
            out = out[0] if isinstance(out, (tuple, list)) else out
            out.retain_grad()
            acts[name] = out
        hooks.append(mod.register_forward_hook(hook))
    try:
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            logits = model(x.detach().requires_grad_(True)).float()
            logits[:, 1].sum().backward()
    finally:
        for h in hooks:
            h.remove()
    out = {"logits": logits.detach()}
    for name, (_m, w) in targets.items():
        a, g = to_nchw(acts[name].detach().float(), w), to_nchw(acts[name].grad.detach().float(), w)
        lo = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(1))
        out[name] = {"lo": lo, "cam": F.interpolate(lo[:, None], size=x.shape[-2:], mode="bilinear",
                                                     align_corners=False)[:, 0], "shape": tuple(acts[name].shape),
                     "act": a}
    return out


def exact_contribution(model, post_norm_act: torch.Tensor) -> torch.Tensor:
    """VMamba logit = sum_p (W[1]-W[0]) . N_p / HW + b: the exact per-position contribution to the glaucoma log-odds."""
    w = model.classifier.head.weight.detach()
    d = (w[1] - w[0])[None, :, None, None]
    return (post_norm_act * d).sum(1) / (post_norm_act.shape[-1] * post_norm_act.shape[-2])


def spearman(a, b):
    from scipy.stats import spearmanr

    r = spearmanr(np.ravel(a), np.ravel(b)).statistic
    return float(r) if np.isfinite(r) else float("nan")


def region_summary(maps: list[np.ndarray], masks: list[np.ndarray]) -> dict:
    from src.xai.metrics import region_metrics

    rows = [region_metrics(m, k) for m, k in zip(maps, masks)]
    e = np.array([r["enrichment"] for r in rows], float)
    hit = np.array([r["pointing_hit"] for r in rows], float)
    area = np.array([r["area_ratio"] for r in rows], float)
    mass = np.array([r["mass_ratio"] for r in rows], float)
    return {"n": len(rows), "enrichment_mean": float(np.nanmean(e)), "enrichment_median": float(np.nanmedian(e)),
            "mass_ratio_mean": float(np.nanmean(mass)), "pointing_hit": float(hit.mean()),
            "pointing_minus_random": float(hit.mean() - area.mean()), "area_ratio_mean": float(area.mean())}


# ----------------------------------------------------------------------------- parts
def part_mapping(items, out):
    """Masks come from the same dataset item as the image (same recorded geometry). Check that they sit on the disc."""
    ratios, inside_fov = [], []
    for it in items:
        im = rgb(it["x"]).mean(-1)
        fov = im > 0.02
        ratios.append(float(im[it["od"]].mean() / im[fov & ~it["od"]].mean()))
        inside_fov.append(float(fov[it["od"]].mean()))
    return {"images": len(items), "od_brightness_ratio_median": float(np.median(ratios)),
            "od_brightness_ratio_min": float(np.min(ratios)), "od_pixels_inside_fov_min": float(np.min(inside_fov)),
            "frame": "384 x 384 model input; masks transformed with the image's own geometry (nearest), CAM upsampled "
                     "bilinearly from the feature grid to the same 384 frame"}


def overlay_grid(rows, out_png, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_r, n_c = len(rows), len(rows[0][1])
    fig, axes = plt.subplots(n_r, n_c, figsize=(1.6 * n_c, 1.75 * n_r))
    axes = np.atleast_2d(axes)
    for r, (label, cells) in enumerate(rows):
        for c, (im, cam, od, oc, cap) in enumerate(cells):
            ax = axes[r, c]
            ax.imshow(im)
            cn = cam / cam.max() if cam.max() > 0 else cam
            ax.imshow(cn, cmap="jet", alpha=0.4)
            ax.contour(od, levels=[0.5], colors="lime", linewidths=0.6)
            ax.contour(oc, levels=[0.5], colors="yellow", linewidths=0.6)
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(cap, fontsize=5.5)
        axes[r, 0].set_ylabel(label, fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def part_overlays(items, ckpt, out, sel):
    from src.xai import gradcam as G

    rows = []
    for name in BASELINE_RUNS:
        m = load_baseline(ckpt, name)
        g = G.GradCAM(m, G.target_module(m, name))
        cells = []
        for it in sel:
            r = g(it["x"][None])
            cells.append((rgb(it["x"]), r["cam"][0].numpy(), it["od"], it["oc"],
                          f"{it['node_id'].split(':')[1][:18]}\ny={it['label']} p={float(r['prob'][0]):.2f}"))
        g.close()
        rows.append((LABEL[name], cells))
        log("overlays", name)
    vm = load_vmamba(ckpt)
    cells_pre, cells_post = [], []
    for it in sel:
        r = multi_cam(vm, it["x"][None], {k: v for k, v in vm_targets(vm).items() if k != "stage3"})
        p = float(torch.softmax(r["logits"], 1)[0, 1])
        cap = f"{it['node_id'].split(':')[1][:18]}\ny={it['label']} p={p:.2f}"
        cells_pre.append((rgb(it["x"]), r["declared_stage4_pre_norm"]["cam"][0].numpy(), it["od"], it["oc"], cap))
        cells_post.append((rgb(it["x"]), r["stage4_post_norm"]["cam"][0].numpy(), it["od"], it["oc"], cap))
    rows += [(LABEL["vmamba_t"], cells_pre), (LABEL["vmamba_t_post"], cells_post)]
    overlay_grid(rows, out / "overlays_validation.png",
                 "Chaksu VALIDATION: Grad-CAM (jet) with reference optic disc (green) and cup (yellow); seed-1 runs")
    log("overlays VMamba-T")
    return {"file": "overlays_validation.png", "images": [it["node_id"] for it in sel]}


def part_sweep(items, ckpt, out, n):
    vm = load_vmamba(ckpt)
    tg = vm_targets(vm)
    maps = {k: [] for k in tg}
    contrib, shapes, agree, act_norm_agree = [], {}, {k: [] for k in tg}, []
    t0 = time.time()
    for i, it in enumerate(items[:n]):
        r = multi_cam(vm, it["x"][None], tg)
        c = exact_contribution(vm, r["stage4_post_norm"]["act"])[0].numpy()        # (12, 12) exact log-odds share
        contrib.append(c)
        for k in tg:
            shapes[k] = r[k]["shape"]
            maps[k].append(r[k]["cam"][0].numpy())
            lo = r[k]["lo"][0].numpy()
            if lo.shape != c.shape:   # stage 3 is 24 x 24: compare at 12 x 12
                lo = F.adaptive_avg_pool2d(torch.as_tensor(lo)[None, None], c.shape)[0, 0].numpy()
            agree[k].append(spearman(lo, np.maximum(c, 0)))
        pre = r["declared_stage4_pre_norm"]["act"][0]
        act_norm_agree.append(spearman(pre.norm(dim=0).numpy(), r["declared_stage4_pre_norm"]["lo"][0].numpy()))
        if i % 20 == 0:
            log(f"sweep {i + 1}/{n}  {time.time() - t0:.0f}s")
    sel = items[:n]
    od, oc = [it["od"] for it in sel], [it["oc"] for it in sel]
    res = {"activation_shapes": {k: list(v) for k, v in shapes.items()}, "layers": {}}
    up = [F.interpolate(torch.as_tensor(np.maximum(c, 0))[None, None], size=(384, 384), mode="bilinear",
                        align_corners=False)[0, 0].numpy() for c in contrib]
    res["layers"]["exact_contribution_positive"] = {"od": region_summary(up, od), "oc": region_summary(up, oc)}
    for k in tg:
        res["layers"][k] = {
            "od": region_summary(maps[k], od), "oc": region_summary(maps[k], oc),
            "spearman_with_exact_contribution_median": float(np.nanmedian(agree[k])),
            "transposed_od": region_summary([m.T for m in maps[k]], od),
            "flip_ud_od": region_summary([m[::-1] for m in maps[k]], od),
            "flip_lr_od": region_summary([m[:, ::-1] for m in maps[k]], od)}
    res["declared_cam_vs_activation_norm_spearman_median"] = float(np.nanmedian(act_norm_agree))
    res["by_label"] = {}
    for y in (0, 1):
        idx = [j for j, it in enumerate(sel) if it["label"] == y]
        res["by_label"][str(y)] = {k: region_summary([maps[k][j] for j in idx], [od[j] for j in idx]) for k in tg}
    np.savez_compressed(out / "sweep_maps_val.npz", node_id=np.array([it["node_id"] for it in sel]),
                        **{k: np.stack([F.adaptive_avg_pool2d(torch.as_tensor(m)[None, None], (48, 48))[0, 0].numpy()
                                        for m in maps[k]]).astype(np.float16) for k in tg})
    return res


def part_random(items, ckpt, out, n):
    vt, vr = load_vmamba(ckpt), load_vmamba(ckpt, trained=False, seed=SEED)
    tg_t = {k: v for k, v in vm_targets(vt).items() if k != "stage3"}
    tg_r = {k: v for k, v in vm_targets(vr).items() if k != "stage3"}
    rho, maps_r = {k: [] for k in tg_t}, {k: [] for k in tg_t}
    sel = items[:n]
    for i, it in enumerate(sel):
        a, b = multi_cam(vt, it["x"][None], tg_t), multi_cam(vr, it["x"][None], tg_r)
        for k in tg_t:
            rho[k].append(spearman(a[k]["lo"][0].numpy(), b[k]["lo"][0].numpy()))
            maps_r[k].append(b[k]["cam"][0].numpy())
        if i % 10 == 0:
            log(f"random {i + 1}/{n}")
    od = [it["od"] for it in sel]
    return {k: {"spearman_trained_vs_random_median": float(np.nanmedian(rho[k])),
                "spearman_trained_vs_random_iqr": [float(np.nanpercentile(rho[k], 25)), float(np.nanpercentile(rho[k], 75))],
                "random_model_od": region_summary(maps_r[k], od)} for k in tg_t}


def part_deletion(items, ckpt, out, n, n_cells=7, draws=5):
    """Change in glaucoma log-odds (l1 - l0) when 32 x 32-pixel cells are set to the mean colour (0 after
    normalisation). n_cells = 7 of 144 cells = 4.9 % of the image (the disc covers ~2.6 %)."""
    vm = load_vmamba(ckpt)
    tg = {k: v for k, v in vm_targets(vm).items() if k != "stage3"}
    rng = np.random.default_rng(SEED)
    res = {k: [] for k in ("top_declared", "top_post_norm", "random_cells", "optic_disc", "disc_shifted")}
    lo_of = lambda logits: (logits[:, 1] - logits[:, 0]).numpy()  # noqa: E731
    for i, it in enumerate(items[:n]):
        x = it["x"]
        r = multi_cam(vm, x[None], tg)
        base = float(lo_of(r["logits"])[0])

        def cells_mask(idx):
            m = torch.zeros(12, 12, dtype=torch.bool)
            m.view(-1)[torch.as_tensor(idx)] = True
            return m.repeat_interleave(32, 0).repeat_interleave(32, 1)

        variants, keys = [], []
        for k, name in (("declared_stage4_pre_norm", "top_declared"), ("stage4_post_norm", "top_post_norm")):
            top = np.argsort(-r[k]["lo"][0].numpy().ravel(), kind="stable")[:n_cells]
            variants.append(cells_mask(top)), keys.append(name)
        for _ in range(draws):
            variants.append(cells_mask(rng.choice(144, n_cells, replace=False))), keys.append("random_cells")
        od = torch.as_tensor(it["od"])
        variants.append(od), keys.append("optic_disc")
        ys, xs = np.nonzero(it["od"])
        fov = rgb(x).mean(-1) > 0.02
        for _ in range(draws):   # the same disc-shaped region moved elsewhere inside the field of view
            for _try in range(50):
                dy, dx = rng.integers(-150, 151, 2)
                y2, x2 = ys + dy, xs + dx
                if y2.min() >= 0 and x2.min() >= 0 and y2.max() < 384 and x2.max() < 384 and fov[y2, x2].mean() > 0.95 \
                        and not it["od"][y2, x2].any():
                    break
            m = torch.zeros(384, 384, dtype=torch.bool)
            m[y2, x2] = True
            variants.append(m), keys.append("disc_shifted")
        batch = torch.stack([torch.where(v[None], torch.zeros_like(x), x) for v in variants])
        with torch.inference_mode():
            lo = lo_of(vm(batch).float())
        for k, v in zip(keys, lo):
            res[k].append((it["label"], float(v - base)))
        if i % 10 == 0:
            log(f"deletion {i + 1}/{n}")

    def summ(vals, y=None):
        v = np.array([d for lab, d in vals if y is None or lab == y])
        return {"mean_delta_logodds": float(v.mean()), "median": float(np.median(v)), "n": int(len(v))}

    return {k: {"all": summ(v), "glaucoma": summ(v, 1), "normal": summ(v, 0)} for k, v in res.items()} | {
        "note": "negative = the occlusion lowered the glaucoma log-odds; per-image means of 5 random draws are pooled"}


def part_attr(items, ckpt, out, n, ig_steps=16, patch=64, stride=32):
    vm = load_vmamba(ckpt)
    tg = {k: v for k, v in vm_targets(vm).items() if k != "stage3"}
    pos = [it for it in items if it["label"] == 1][: n // 2]
    neg = [it for it in items if it["label"] == 0][: n - len(pos)]
    sel = pos + neg
    maps = {k: [] for k in ("gradcam_declared", "gradcam_post_norm", "occlusion", "integrated_gradients")}
    for i, it in enumerate(sel):
        x = it["x"]
        r = multi_cam(vm, x[None], tg)
        maps["gradcam_declared"].append(r["declared_stage4_pre_norm"]["cam"][0].numpy())
        maps["gradcam_post_norm"].append(r["stage4_post_norm"]["cam"][0].numpy())
        base = r["logits"][0, 1] - r["logits"][0, 0]
        # occlusion sensitivity: drop in glaucoma log-odds when a patch is set to the mean colour
        heat, cnt = np.zeros((384, 384)), np.zeros((384, 384))
        coords = [(y, xx) for y in range(0, 384 - patch + 1, stride) for xx in range(0, 384 - patch + 1, stride)]
        for b in range(0, len(coords), 12):
            chunk = coords[b:b + 12]
            batch = x[None].repeat(len(chunk), 1, 1, 1)
            for j, (y, xx) in enumerate(chunk):
                batch[j, :, y:y + patch, xx:xx + patch] = 0
            with torch.inference_mode():
                lg = vm(batch).float()
            for (y, xx), v in zip(chunk, (base - (lg[:, 1] - lg[:, 0])).numpy()):
                heat[y:y + patch, xx:xx + patch] += v
                cnt[y:y + patch, xx:xx + patch] += 1
        maps["occlusion"].append(np.maximum(heat / np.maximum(cnt, 1), 0))
        # integrated gradients of the glaucoma log-odds from the mean-colour baseline (0)
        grads = torch.zeros_like(x)
        alphas = (torch.arange(ig_steps) + 0.5) / ig_steps
        for b in range(0, ig_steps, 4):
            a_ = alphas[b:b + 4][:, None, None, None]
            xi = (a_ * x[None]).requires_grad_(True)
            with torch.enable_grad():
                lg = vm(xi).float()
                (lg[:, 1] - lg[:, 0]).sum().backward()
            grads += xi.grad.sum(0)
        ig = (x * grads / ig_steps).sum(0).numpy()
        maps["integrated_gradients"].append(np.abs(ig))
        log(f"attr {i + 1}/{len(sel)}")
    od, oc = [it["od"] for it in sel], [it["oc"] for it in sel]
    res = {k: {"od": region_summary(v, od), "oc": region_summary(v, oc)} for k, v in maps.items()}
    res["images"] = [it["node_id"] for it in sel]
    res["agreement_spearman_median"] = {
        f"{a}~{b}": float(np.median([spearman(F.adaptive_avg_pool2d(torch.as_tensor(p)[None, None], (24, 24)).numpy(),
                                              F.adaptive_avg_pool2d(torch.as_tensor(q)[None, None], (24, 24)).numpy())
                                     for p, q in zip(maps[a], maps[b])]))
        for a, b in (("gradcam_declared", "occlusion"), ("gradcam_post_norm", "occlusion"),
                     ("gradcam_declared", "integrated_gradients"), ("gradcam_post_norm", "integrated_gradients"),
                     ("occlusion", "integrated_gradients"))}
    rows = [(k.replace("_", " "), [(rgb(it["x"]), m, it["od"], it["oc"], f"{it['node_id'].split(':')[1][:18]}\ny={it['label']}")
                                   for it, m in zip(sel, v)]) for k, v in maps.items()]
    overlay_grid(rows, out / "attribution_methods_validation.png",
                 "VMamba-T A0 seed 1, Chaksu VALIDATION: Grad-CAM (declared / post-norm) vs occlusion vs Integrated Gradients")
    return res


def part_scancheck(items, ckpt, out):
    """Same image, same weights: Grad-CAM with the chunked scan vs VMamba's own reference scan."""
    res = {}
    for scan in ("chunked", "reference"):
        vm = load_vmamba(ckpt, scan=scan)
        t0 = time.time()
        r = multi_cam(vm, items[0]["x"][None], {k: v for k, v in vm_targets(vm).items() if k != "stage3"})
        res[scan] = {k: r[k]["lo"][0].numpy() for k in ("declared_stage4_pre_norm", "stage4_post_norm")}
        res[scan + "_seconds"] = round(time.time() - t0, 1)
        log("scancheck", scan)
    out_ = {"seconds": {s: res[s + "_seconds"] for s in ("chunked", "reference")}}
    for k in ("declared_stage4_pre_norm", "stage4_post_norm"):
        a, b = res["chunked"][k], res["reference"][k]
        out_[k] = {"max_abs_diff": float(np.abs(a - b).max()), "max_value": float(np.abs(b).max())}
    return out_


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints", required=True)
    ap.add_argument("--out", default=str(REPO / "reports" / "xai_audit"))
    ap.add_argument("--profile", default=None)
    ap.add_argument("--parts", nargs="*", default=["mapping", "scancheck", "overlays", "deletion", "sweep", "random", "attr"])
    ap.add_argument("--n-sweep", type=int, default=201)
    ap.add_argument("--n-random", type=int, default=40)
    ap.add_argument("--n-deletion", type=int, default=60)
    ap.add_argument("--n-attr", type=int, default=10)
    a = ap.parse_args(argv)
    torch.set_grad_enabled(False)
    out, ckpt = Path(a.out), Path(a.checkpoints)
    out.mkdir(parents=True, exist_ok=True)
    items = load_val(a.profile)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(items))     # one fixed random order of the validation images, used by every part
    items = [items[i] for i in order]
    pos = [it for it in items if it["label"] == 1]
    neg = [it for it in items if it["label"] == 0]
    overlay_sel = pos[:5] + neg[:5]
    log(f"validation images: {len(items)} ({len(pos)} glaucoma suspect)")
    path = out / "audit_results.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    results["meta"] = {"split": "val (Chaksu)", "run": VM_RUN, "seed": SEED, "device": "cpu", "scan": "chunked",
                       "date": time.strftime("%Y-%m-%d")}
    for part in a.parts:
        t0 = time.time()
        if part == "mapping":
            results[part] = part_mapping(items, out)
        elif part == "overlays":
            results[part] = part_overlays(items, ckpt, out, overlay_sel)
        elif part == "sweep":
            results[part] = part_sweep(items, ckpt, out, a.n_sweep)
        elif part == "random":
            results[part] = part_random(items, ckpt, out, a.n_random)
        elif part == "deletion":
            results[part] = part_deletion(items, ckpt, out, a.n_deletion)
        elif part == "attr":
            results[part] = part_attr(items, ckpt, out, a.n_attr)
        elif part == "scancheck":
            results[part] = part_scancheck(items, ckpt, out)
        results.setdefault("seconds", {})[part] = round(time.time() - t0, 1)
        path.write_text(json.dumps(results, indent=2) + "\n")
        log(f"part {part} done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
