"""CPU tests for src/train.py on a synthetic on-disk dataset with a tiny model (no real data)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")
from PIL import Image  # noqa: E402

import src.train as T  # noqa: E402
from src.data.datasets import FundusDataset  # noqa: E402
from src.data.loader import make_loader  # noqa: E402
from src.data.paths import load_data_roots  # noqa: E402
from src.data.unify import UNIFIED_COLUMNS  # noqa: E402

KEYS = ("chaksu", "refuge2", "origa", "papila", "acrima", "rimone_dl")


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 5, stride=8), torch.nn.ReLU(),
                                       torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(4, 2))

    def forward(self, x):
        return self.net(x)


@pytest.fixture()
def layout(tmp_path: Path, monkeypatch):
    for d in KEYS:
        (tmp_path / d).mkdir()
    rows = []
    rng = np.random.default_rng(0)
    for i in range(14):
        split = "train" if i < 9 else "val"
        label = str(i % 2)
        img = np.full((96, 96, 3), 60 + 120 * (i % 2), np.uint8) + rng.integers(0, 30, (96, 96, 3), dtype=np.uint8)
        rel = f"img/{i}.png"
        (tmp_path / "acrima" / "img").mkdir(exist_ok=True)
        Image.fromarray(img).save(tmp_path / "acrima" / rel)
        row = {c: "" for c in UNIFIED_COLUMNS}
        row.update(node_id=f"acrima:{i}", dataset="acrima", image_id=str(i), relative_path=rel, fov_type="crop",
                   split=split, label=label, binary_eligible="true", group_id=f"acrima_G{i}")
        rows.append(row)
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(rows, columns=UNIFIED_COLUMNS).to_csv(manifest, index=False)
    (tmp_path / "split_report.json").write_text("{}", encoding="utf-8")
    cfg = tmp_path / "data.yaml"
    cfg.write_text("local:\n" + "".join(f"  {d}: {(tmp_path / d).as_posix()}\n" for d in KEYS)
                   + "kaggle:\n" + "".join(f"  {d}: /kaggle/{d}\n" for d in KEYS), encoding="utf-8")
    monkeypatch.setattr(T, "build_model", lambda cfg: Tiny())
    return tmp_path, manifest, load_data_roots("local", cfg)


def _cfg(**kw):
    c = T.load_config(None, {"model": "tiny", "dataset": "acrima", "seed": 3, "epochs": 3, "warmup_epochs": 1,
                             "batch_size": 2, "accum_steps": 2, "num_workers": 0, "amp": False, "lr": 1e-2,
                             "patience": 10, "eval_batch_size": 4, **kw})
    return c


def test_lr_schedule_warmup_then_cosine() -> None:
    f = [T.lr_factor(u, 4, 20) for u in range(20)]
    assert f[:4] == [0.25, 0.5, 0.75, 1.0] and f[4] == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(f[4:], f[5:])) and f[-1] < 0.05


def test_partial_accumulation_equals_single_weighted_batch(layout) -> None:
    _, manifest, roots = layout
    ds = FundusDataset(pd.read_csv(manifest, dtype=str, keep_default_na=False), split="train", roots=roots)
    batches = list(make_loader(ds, batch_size=4, shuffle=False, seed=0))  # sizes 4, 4, 1
    weights = T.class_weights(ds.rows.label.astype(int).to_numpy())
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    m1, m2 = Tiny(), Tiny()
    T.accumulate_group(m1, batches[1:], weights, torch.device("cpu"), scaler, False, "global")  # 4 + 1 (partial)
    whole = {k: torch.cat([b[k] for b in batches[1:]]) for k in ("image", "label")}
    T.accumulate_group(m2, [whole], weights, torch.device("cpu"), scaler, False, "global")
    for p, q in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(p.grad, q.grad, atol=1e-6)


def test_amp_skipped_step_does_not_advance_schedule() -> None:
    model = Tiny()
    opt = torch.optim.AdamW(model.parameters(), lr=1.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda u: T.lr_factor(u, 2, 10))

    class FakeScaler:
        def __init__(self, scales):
            self.scales = list(scales)

        def unscale_(self, o):
            pass

        def get_scale(self):
            return self.scales[0]

        def step(self, o):
            pass

        def update(self):
            self.scales.pop(0)

    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    state = {"updates": 0, "skipped": 0}
    assert T.apply_update(model, opt, FakeScaler([8.0, 4.0]), sched, state, True, 1.0, 3) is False
    assert state == {"updates": 0, "skipped": 1, "consecutive_skips": 1} and sched.last_epoch == 0
    assert T.apply_update(model, opt, FakeScaler([4.0, 4.0]), sched, state, True, 1.0, 3) is True
    assert state["updates"] == 1 and state["consecutive_skips"] == 0 and sched.last_epoch == 1
    with pytest.raises(FloatingPointError):
        for _ in range(5):
            T.apply_update(model, opt, FakeScaler([8.0, 4.0]), sched, state, True, 1.0, 3)


def test_full_run_artifacts_predictions_and_refusal(layout) -> None:
    tmp, manifest, roots = layout
    cfg = _cfg()
    run = T.train(cfg, tmp / "runs", torch.device("cpu"), manifest_path=manifest, roots=roots, require_frozen=False)
    done = json.loads((run / "COMPLETE.json").read_text())
    hist = pd.read_csv(run / "history.csv")
    assert len(hist) == 3 and done["epochs_run"] == 3 and not (run / "last.pt").exists()
    assert done["updates"] == 3 * math.ceil(math.ceil(9 / 2) / 2)  # 3 epochs x 3 updates (5 batches, accum 2)
    preds = pd.read_parquet(run / "preds_val.parquet")
    assert len(preds) == 5 and preds.node_id.is_unique and set(preds.split) == {"val"}
    assert np.allclose(preds.prob, 1 / (1 + np.exp(-preds.logit)), atol=1e-6)
    assert done["best_epoch"] == int(hist.val_auc.idxmax())  # first maximum (ties keep earlier epoch)
    # Same run id, different optimisation setting -> refused instead of overwriting the experiment.
    with pytest.raises(T.ResumeMismatch):
        T.train({**cfg, "weight_decay": 0.1}, tmp / "runs", torch.device("cpu"), manifest_path=manifest, roots=roots,
                require_frozen=False)


def test_interrupted_run_resumes_to_identical_result(layout, monkeypatch) -> None:
    tmp, manifest, roots = layout
    cfg = _cfg()
    ref = T.train(cfg, tmp / "ref", torch.device("cpu"), manifest_path=manifest, roots=roots, require_frozen=False,
                  keep_last=True)
    real_eval = T.evaluate_val
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:  # crash during epoch 1's validation
            raise KeyboardInterrupt("simulated session end")
        return real_eval(*a, **k)

    monkeypatch.setattr(T, "evaluate_val", flaky)
    with pytest.raises(KeyboardInterrupt):
        T.train(cfg, tmp / "res", torch.device("cpu"), manifest_path=manifest, roots=roots, require_frozen=False,
                keep_last=True)
    run = tmp / "res" / T.run_id(cfg)
    assert list(run.glob("FAILED_*.json")) and (run / "last.pt").exists() and not (run / "COMPLETE.json").exists()
    monkeypatch.setattr(T, "evaluate_val", real_eval)
    T.train(cfg, tmp / "res", torch.device("cpu"), manifest_path=manifest, roots=roots, require_frozen=False,
            keep_last=True)
    a = torch.load(ref / "last.pt", weights_only=False)
    b = torch.load(run / "last.pt", weights_only=False)
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k
    assert a["state"]["updates"] == b["state"]["updates"]
    pa, pb = pd.read_parquet(ref / "preds_val.parquet"), pd.read_parquet(run / "preds_val.parquet")
    assert np.array_equal(pa.prob.to_numpy(), pb.prob.to_numpy())


def test_cli_refuses_final_flag() -> None:
    with pytest.raises(SystemExit, match="never touches the test split"):
        T.main(["--config", "x.yaml", "--seed", "1", "--final"])


def test_dual_view_on_crop_dataset_needs_no_crop_cache_and_logs_do_not_break_completion(layout, monkeypatch) -> None:
    tmp, manifest, roots = layout

    class TinyDual(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.g, self.l = Tiny(), Tiny()

        def forward(self, g, l):
            return self.g(g) + self.l(l)

    monkeypatch.setattr(T, "build_model", lambda cfg: TinyDual())
    cfg = _cfg(views="dual", fusion="gate", epochs=1)
    run = T.train(cfg, tmp / "runs", torch.device("cpu"), manifest_path=manifest, roots=roots, require_frozen=False)
    assert (run / "COMPLETE.json").exists()
    # appending to a log after completion must not invalidate the verified completion
    import sys as _s
    _s.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_matrix as RM

    (run / "train.log").write_text("late log line\n")
    assert RM.completion_status(run) == "complete"
    (run / "history.csv").write_text("tampered\n")
    with pytest.raises(RM.StaleCompletion):
        RM.completion_status(run)
