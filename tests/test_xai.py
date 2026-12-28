"""Grad-CAM mechanics and saliency metrics (CPU; VMamba itself needs CUDA and is checked in the GPU pilot)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from src.xai import gradcam as G  # noqa: E402
from src.xai import metrics as XM  # noqa: E402


class Toy(torch.nn.Module):
    """features: ch0 = red channel, ch1 = -red; glaucoma logit = mean(ch0) - mean(ch1)/10 (known saliency)."""

    num_features = 2

    def __init__(self, channels_last=False):
        super().__init__()
        self.channels_last = channels_last
        self.stage = torch.nn.Identity()
        self.head = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.head.weight.copy_(torch.tensor([[0.0, 1.0], [1.0, -0.1]]))

    def forward(self, x):
        f = torch.cat([x[:, :1], -x[:, :1]], dim=1)
        f = self.stage(f.permute(0, 2, 3, 1) if self.channels_last else f)
        f = f.permute(0, 3, 1, 2) if self.channels_last else f
        return self.head(f.mean(dim=(2, 3)))


def _image():
    x = torch.zeros(1, 3, 32, 32)
    x[:, :, 4:10, 20:28] = 1.0  # bright patch: rows 4-9, columns 20-27
    return x


@pytest.mark.parametrize("channels_last", [False, True])
def test_gradcam_peaks_on_known_evidence_and_hooks_fire(channels_last) -> None:
    m = Toy(channels_last)
    for p in m.parameters():
        p.requires_grad_(False)  # gradients must still reach the activation
    cam = G.GradCAM(m, m.stage)
    out = cam(_image())
    assert cam.calls == 1 and out["grad_abs_mean"] > 0 and out["cam"].shape == (1, 32, 32)
    c = out["cam"][0].numpy()
    r, col = np.unravel_index(int(np.argmax(c)), c.shape)
    assert 4 <= r <= 9 and 20 <= col <= 27
    assert G.check_map(out["cam"]) == {"finite": [True], "nonconstant": [True]}
    assert out["prob"].shape == (1,) and torch.allclose(out["prob"], torch.softmax(out["logits"], 1)[:, 1])
    cam.close()


def test_class_index_selects_the_requested_score() -> None:
    m = Toy()
    cam = G.GradCAM(m, m.stage)
    c1 = cam(_image(), class_idx=1)["cam"]
    c0 = cam(_image(), class_idx=0)["cam"]  # class 0 score = mean(-red): weight negative on red -> ReLU zeroes it
    assert c1.max() > 0 and float(c0.max()) == 0.0
    with pytest.raises(ValueError, match="logits"):
        cam(_image(), class_idx=5)


def test_layout_conversion() -> None:
    a = torch.randn(2, 8, 3, 3)
    assert torch.equal(G.to_nchw(a, 8), a)
    assert torch.equal(G.to_nchw(a.permute(0, 2, 3, 1), 8), a)
    tok = torch.randn(2, 1 + 16, 8)  # 1 prefix token + 4 x 4 grid
    g = G.to_nchw(tok, 8, prefix_tokens=1)
    assert g.shape == (2, 8, 4, 4) and torch.equal(g[0, :, 0, 1], tok[0, 2])
    with pytest.raises(ValueError):
        G.to_nchw(torch.randn(2, 5, 3, 3), 8)


@pytest.mark.parametrize("name", ["resnet50", "convnext_t", "vit_s16", "maxvit_t", "mambaout_t"])
def test_real_backbones_produce_valid_maps(name) -> None:
    from src.models.backbones import build_backbone

    torch.manual_seed(0)
    m = build_backbone(name, num_classes=2, pretrained=False).eval()
    cam = G.GradCAM(m, G.target_module(m, name))
    out = cam(torch.randn(1, 3, 384, 384))
    assert cam.calls == 1 and out["cam"].shape == (1, 384, 384) and out["grad_abs_mean"] > 0
    assert torch.isfinite(out["cam"]).all() and out["cam_lowres"].shape[-1] in (12, 24)
    cam.close()


def test_region_metrics_values_and_degenerate_cases() -> None:
    cam = np.zeros((4, 4)); cam[0, 0] = 3.0; cam[3, 3] = 1.0
    reg = np.zeros((4, 4), np.uint8); reg[:2, :2] = 1
    r = XM.region_metrics(cam, reg)
    assert r["mass_ratio"] == 0.75 and r["area_ratio"] == 0.25 and r["enrichment"] == 3.0 and r["pointing_hit"]
    tie = np.ones((4, 4))  # all pixels maximal: first maximum (0, 0) is inside; 4/16 of maxima inside
    t = XM.region_metrics(tie, reg)
    assert t["pointing_hit"] and t["peak_fraction_inside"] == 0.25
    z = XM.region_metrics(np.zeros((4, 4)), reg)
    assert np.isnan(z["mass_ratio"]) and z["map_zero"] and not z["pointing_hit"]
    e = XM.region_metrics(cam, np.zeros((4, 4)))
    assert e["region_empty"] and np.isnan(e["enrichment"])


def test_deletion_insertion_mechanics_and_random_control() -> None:
    x = torch.zeros(3, 8, 8)
    x[0, :2, :] = 1.0  # evidence: top two rows of channel 0

    def score(batch):  # "probability" = mean of channel 0
        return batch[:, 0].mean(dim=(1, 2))

    cam = np.zeros((8, 8)); cam[:2, :] = 1.0
    rng = np.random.default_rng(0)
    order = XM.saliency_order(cam, rng)
    assert set(order[:16]) == set(range(16))  # the 16 salient pixels come first
    d = XM.perturbation_curve(score, x, order, "deletion", steps=4)
    i = XM.perturbation_curve(score, x, order, "insertion", steps=4)
    assert d[0] == pytest.approx(0.25) and d[-1] == 0.0 and i[0] == 0.0 and i[-1] == pytest.approx(0.25)
    assert d[1] == 0.0  # the first quarter of pixels removed is exactly the evidence
    res = XM.deletion_insertion(score, x, cam, steps=4, random_orders=3, seed=1)
    assert res["deletion"]["auc"] < res["deletion"]["random_auc_mean"]
    assert res["insertion"]["auc"] > res["insertion"]["random_auc_mean"]
    assert res == XM.deletion_insertion(score, x, cam, steps=4, random_orders=3, seed=1)  # reproducible
    assert XM.curve_auc(np.array([1.0, 1.0])) == 1.0



def test_vmamba_target_is_the_predeclared_last_stage() -> None:
    m = torch.nn.Module()
    m.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
    m.classifier = torch.nn.Sequential()
    m.classifier.add_module("norm", torch.nn.Identity())
    assert G.target_module(m, "vmamba_t") is m.layers[-1]
