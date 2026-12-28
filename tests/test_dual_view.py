"""Dual-view model: shapes, fusion modes, shared weights, gradients, gate behaviour, checkpoint round trip.

Real timm backbones (convnext_t, mambaout_t, randomly initialised) on CPU at a small input; VMamba
needs the CUDA extension and is covered by the Kaggle GPU integration run.
"""

from __future__ import annotations

import io

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from src.models.dual_view import ViewModel, build_view_model, gate_summary  # noqa: E402


class Toy(torch.nn.Module):
    def __init__(self, d=6):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, d, 3, stride=4)
        self.norm = torch.nn.LayerNorm(d)

    def forward(self, x):
        return self.norm(self.conv(x).mean(dim=(2, 3)))


@pytest.mark.parametrize("fusion", ["concat", "gate"])
def test_dual_shapes_finite_and_both_branches_get_gradients(fusion) -> None:
    torch.manual_seed(0)
    m = ViewModel(Toy(), 6, "dual", fusion)
    g, l = torch.randn(3, 3, 32, 32, requires_grad=True), torch.randn(3, 3, 32, 32, requires_grad=True)
    out = m(g, l)
    assert out.shape == (3, 2) and torch.isfinite(out).all()
    out.sum().backward()
    assert g.grad.abs().sum() > 0 and l.grad.abs().sum() > 0  # both views influence the output
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    if fusion == "gate":
        assert m.gate.weight.grad.abs().sum() > 0
        s = gate_summary(m.last_gate)
        assert 0 < s["mean"] < 1 and s["n"] == 3 and s["d"] == 6


def test_backbone_is_shared_between_views() -> None:
    m = ViewModel(Toy(), 6, "dual", "gate")
    ids = {id(p) for p in m.backbone.parameters()}
    assert len(list(m.backbone.parameters())) == len(ids)  # one parameter set
    x = torch.randn(2, 3, 32, 32)
    # identical views -> identical branch features -> fused == either feature, independent of the gate
    f = m.features(x)
    out = m(x, x)
    assert torch.allclose(out, m.head(f), atol=1e-6)


def test_gate_starts_neutral_and_local_only_path() -> None:
    m = ViewModel(Toy(), 6, "dual", "gate")
    with torch.no_grad():
        m.gate.weight.zero_()
    m(torch.randn(2, 3, 32, 32), torch.randn(2, 3, 32, 32))
    assert torch.allclose(m.last_gate, torch.full_like(m.last_gate, 0.5))
    loc = ViewModel(Toy(), 6, "local", None)
    assert loc(torch.randn(2, 3, 32, 32)).shape == (2, 2)
    with pytest.raises(ValueError):
        loc(torch.randn(2, 3, 32, 32), torch.randn(2, 3, 32, 32))
    with pytest.raises(ValueError):
        ViewModel(Toy(), 6, "dual", "sum")


@pytest.mark.parametrize("name", ["convnext_t", "mambaout_t"])
def test_real_timm_backbones_and_checkpoint_round_trip(name) -> None:
    torch.manual_seed(0)
    m = build_view_model(name, views="dual", fusion="gate", pretrained=False).eval()
    x = torch.randn(2, 3, 96, 96)
    with torch.no_grad():
        a = m(x, x.flip(-1))
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    buf.seek(0)
    m2 = build_view_model(name, views="dual", fusion="gate", pretrained=False).eval()
    m2.load_state_dict(torch.load(buf, weights_only=True), strict=True)
    with torch.no_grad():
        b = m2(x, x.flip(-1))
    assert a.shape == (2, 2) and torch.allclose(a, b)
    # train/eval mode reaches the backbone's normalisation/dropout layers
    m.train()
    assert all(mod.training for mod in m.modules())
