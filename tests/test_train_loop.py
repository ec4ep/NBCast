"""The shared training loop (TASKS M1-01) on a synthetic root with a tiny model, on CPU."""

from __future__ import annotations

import itertools
import json

import numpy as np
import pytest
import torch
from torch import nn

from nhabe.data.masks import MaskConfig
from nhabe.data.reader import EventReader
from nhabe.data.sampler import SamplerConfig
from nhabe.models.model_b import TorchForecaster
from nhabe.train.api import TrainConfig
from nhabe.train.loop import choose, train, validate

CASES = ("202108011200", "202108021200")
SCFG = SamplerConfig(crop=32, stride=16)  # 64² synthetic grid -> 3 x 3 crop origins


class Tiny(nn.Module):
    """A 1x1 convolution from the 9 inputs to the 20 leads: enough to learn the synthetic ramp."""

    def __init__(self, cfg: TrainConfig, poison_at: int | None = None):
        super().__init__()
        self.name, self.cfg, self.poison_at = cfg.run, cfg, poison_at
        self.conv = nn.Conv2d(9, 20, 1)

    def predict_mm(self, x):
        return self.conv(x)

    def param_groups(self, cfg):
        return {"main": [{"params": list(self.parameters())}]}

    def training_step(self, batch, opt, step):
        pred = self.conv(batch["x"])
        loss = (((pred - batch["y"]) ** 2) * batch["mask"]).sum() / batch["mask"].sum().clamp(min=1)
        if self.poison_at is not None and step >= self.poison_at:
            loss = loss * float("nan")
        opt["main"].zero_grad()
        loss.backward()
        opt["main"].step()
        return {"loss": float(loss.detach())}

    def forecaster(self):
        return TorchForecaster(self, self.name)


def setup(root_factory, tmp_path, **cfg_kw):
    root = root_factory(tmp_path / "data", event_ids=CASES)
    reader = EventReader(root, mask_cfg=MaskConfig(region_side=64))
    cfg = TrainConfig(run="tiny", model="tiny", lr=1e-2, batch_size=2, num_workers=0, bf16=False, log_every=5,
                      val_every=20, **cfg_kw)
    weights = np.ones((len(CASES), 3, 3))
    return cfg, reader, weights


def run(cfg, reader, weights, tmp_path, model=None, clock=None):
    kw = {"clock": clock} if clock else {}
    return train(cfg, model or Tiny(cfg), reader, list(CASES), weights, list(CASES[:1]), list(CASES),
                 tmp_path / "runs" / cfg.run, device="cpu", writable_roots=[tmp_path], sampler_cfg=SCFG, **kw)


def records(tmp_path):
    return [json.loads(line) for line in (tmp_path / "runs" / "tiny" / "log.jsonl").read_text().splitlines()]


def test_loss_decreases_and_run_is_recorded(root_factory, tmp_path):
    cfg, reader, weights = setup(root_factory, tmp_path, max_steps=60)
    selected = run(cfg, reader, weights, tmp_path)
    logs = [r for r in records(tmp_path) if "loss" in r]
    assert logs[-1]["loss"] < logs[0]["loss"]
    assert {"step", "lr", "s_per_iter", "vram_peak_gb", "hours", "loss"} <= set(logs[0])
    assert any("val_indep_P" in r for r in records(tmp_path))
    out = tmp_path / "runs" / "tiny"
    assert (out / "ckpt_best.pt").exists() and (out / "ckpt_last.pt").exists()
    assert selected["chosen"] in ("best", "last") and selected["steps"] == 60
    assert json.loads((out / "meta.json").read_text())["config"]["run"] == "tiny"


def test_resume_continues_from_the_last_checkpoint(root_factory, tmp_path):
    cfg, reader, weights = setup(root_factory, tmp_path, max_steps=20)
    run(cfg, reader, weights, tmp_path)
    cfg.max_steps = 40
    run(cfg, reader, weights, tmp_path)
    meta = json.loads((tmp_path / "runs" / "tiny" / "meta.json").read_text())
    assert meta["resumed_at_step"] == 20
    assert max(r["step"] for r in records(tmp_path)) == 40


def test_time_cap_stops_the_run(root_factory, tmp_path):
    cfg, reader, weights = setup(root_factory, tmp_path, max_steps=1000, max_hours=0.6)
    ticks = itertools.count(step=0.25 * 3600)  # every clock read advances 15 minutes
    selected = run(cfg, reader, weights, tmp_path, clock=lambda: next(ticks))
    assert selected["stopped_by"] == "max_hours" and selected["steps"] < 5


def test_final_reserve_is_taken_from_the_time_cap(root_factory, tmp_path):
    steps = {}
    for reserve in (0.75, 2.5):
        cfg, reader, weights = setup(root_factory, tmp_path / str(reserve), max_steps=1000, max_hours=3.0,
                                     final_reserve_h=reserve)
        ticks = itertools.count(step=0.25 * 3600)
        steps[reserve] = run(cfg, reader, weights, tmp_path / str(reserve), clock=lambda t=ticks: next(t))["steps"]
    assert 0 < steps[2.5] < steps[0.75]


def test_non_finite_loss_stops_with_a_checkpoint(root_factory, tmp_path):
    cfg, reader, weights = setup(root_factory, tmp_path, max_steps=30)
    with pytest.raises(FloatingPointError):
        run(cfg, reader, weights, tmp_path, model=Tiny(cfg, poison_at=3))
    assert (tmp_path / "runs" / "tiny" / "ckpt_nan.pt").exists()


def test_validation_refuses_test(root_factory, tmp_path):
    cfg, reader, _ = setup(root_factory, tmp_path)
    with pytest.raises(ValueError):
        validate(Tiny(cfg), reader, list(CASES), "test_indep")


def test_forecaster_contract_shape(root_factory, tmp_path):
    cfg, reader, _ = setup(root_factory, tmp_path)
    y = Tiny(cfg).forecaster().predict(np.zeros((9, 64, 64), np.float32), event_id="c", seed=0)
    assert y.shape == (1, 20, 64, 64) and y.dtype == np.float32 and y.min() >= 0
    assert torch.is_grad_enabled()


def test_init_starts_from_another_run_but_resume_wins(root_factory, tmp_path):
    cfg, reader, weights = setup(root_factory, tmp_path, max_steps=5)
    donor = Tiny(cfg)
    torch.nn.init.constant_(donor.conv.weight, 0.5)
    torch.save({"model": donor.state_dict()}, tmp_path / "donor.pt")
    cfg.init = str(tmp_path / "donor.pt")
    cfg.lr = 0.0
    m = Tiny(cfg)
    run(cfg, reader, weights, tmp_path, model=m)
    torch.testing.assert_close(m.conv.weight, donor.conv.weight)
    cfg.max_steps, other = 8, Tiny(cfg)  # resumes from ckpt_last of this run, not from init
    torch.nn.init.constant_(donor.conv.weight, -1.0)
    torch.save({"model": donor.state_dict()}, tmp_path / "donor.pt")
    run(cfg, reader, weights, tmp_path, model=other)
    torch.testing.assert_close(other.conv.weight, torch.full_like(other.conv.weight, 0.5))


class VelocityTiny(Tiny):
    def training_step(self, batch, opt, step):
        assert batch["vel"].shape == (self.cfg.batch_size, 13, 32, 32)
        return super().training_step(batch, opt, step)


class FakeVelocityReader:
    def has(self, event_id):
        return True

    def load(self, event_id):
        from nhabe.data.velocity import VelocityArrays

        z = np.zeros((3, 64, 64), np.float32)
        return VelocityArrays(event_id, z + 3.0, z, z, np.full(3, 15.8, np.float32))


def test_velocity_runs_get_velocity_crops(root_factory, tmp_path):
    cfg, reader, weights = setup(root_factory, tmp_path, max_steps=4)
    selected = train(cfg, VelocityTiny(cfg), reader, list(CASES), weights, list(CASES[:1]), list(CASES),
                     tmp_path / "runs" / cfg.run, device="cpu", writable_roots=[tmp_path], sampler_cfg=SCFG,
                     vel_reader=FakeVelocityReader())
    assert selected["steps"] == 4


def test_last_checkpoint_carries_the_updated_best(root_factory, tmp_path):
    """A resume must not forget a best score reached at the last validation (it would let a worse checkpoint
    overwrite ckpt_best)."""
    cfg, reader, weights = setup(root_factory, tmp_path, max_steps=40)
    with pytest.raises(FloatingPointError):  # crash right after the validation at step 20
        run(cfg, reader, weights, tmp_path, model=Tiny(cfg, poison_at=21))
    vals = [r["val_indep_P"] for r in records(tmp_path) if "val_indep_P" in r]
    last = torch.load(tmp_path / "runs" / "tiny" / "ckpt_last.pt", weights_only=False)
    assert last["step"] == 20 and last["best"][0] == max(vals)


def test_time_cap_counts_every_resumed_segment(root_factory, tmp_path):
    cfg, reader, weights = setup(root_factory, tmp_path, max_steps=10, max_hours=1.0, final_reserve_h=0.0)
    ticks = itertools.count(step=60.0)  # one minute per clock read
    run(cfg, reader, weights, tmp_path, clock=lambda: next(ticks))
    spent = torch.load(tmp_path / "runs" / "tiny" / "ckpt_last.pt", weights_only=False)["elapsed_s"]
    assert spent > 0
    cfg.max_steps = 10_000
    ticks2 = itertools.count(step=60.0)
    selected = run(cfg, reader, weights, tmp_path, clock=lambda: next(ticks2))
    assert selected["stopped_by"] == "max_hours"
    segment2 = next(ticks2)  # clock time used by the resumed process (+ one read)
    total = torch.load(tmp_path / "runs" / "tiny" / "ckpt_last.pt", weights_only=False)["elapsed_s"]
    assert total == pytest.approx(spent + segment2, abs=180)  # both segments count, not just the last
    assert 3600 <= total < 3600 + 600 and selected["hours"] == pytest.approx(total / 3600, abs=0.05)


def test_lr_schedule_follows_time_when_the_cap_binds_first():
    from nhabe.train.loop import WARMUP_STEPS, lr_factor

    assert lr_factor(WARMUP_STEPS + 10, 100_000, time_frac=1.0) == pytest.approx(0.0, abs=1e-12)
    assert lr_factor(WARMUP_STEPS + 10, 100_000, time_frac=0.5) == pytest.approx(0.5, abs=1e-3)
    assert lr_factor(50_000, 100_000, time_frac=0.0) == lr_factor(50_000, 100_000)


def test_resume_keeps_the_provenance_of_earlier_segments(root_factory, tmp_path):
    cfg, reader, weights = setup(root_factory, tmp_path, max_steps=10)
    run(cfg, reader, weights, tmp_path)
    cfg.max_steps = 20
    run(cfg, reader, weights, tmp_path)
    meta = json.loads((tmp_path / "runs" / "tiny" / "meta.json").read_text())
    assert [s["resumed_at_step"] for s in meta["segments"]] == [0, 10]


class Blur(Tiny):
    """Never reaches 10 mm/h, so P = 0 at every validation (B0's MSE in T space at long leads); its CSI(>=1) still
    improves with training, which is what must break the tie."""

    def predict_mm(self, x):
        return self.conv(x).clamp(max=5.0)


def test_ties_on_p_are_broken_by_csi1_then_by_the_later_checkpoint(root_factory, tmp_path):
    cfg, reader, weights = setup(root_factory, tmp_path, max_steps=60)
    selected = run(cfg, reader, weights, tmp_path, model=Blur(cfg))
    vals = [r for r in records(tmp_path) if "val_indep_P" in r]
    assert all(r["val_indep_P"] == 0 for r in vals) and all("val_indep_csi1" in r for r in vals)
    best = torch.load(tmp_path / "runs" / "tiny" / "ckpt_best.pt", weights_only=False)
    top = max(vals, key=lambda r: (r["val_indep_P"], r["val_indep_csi1"], r["step"]))
    assert best["step"] == top["step"]
    assert set(selected["val_csi1"]) == set(selected["val_P"])


def test_final_choice_order():
    assert choose({"best": (0.0, 0.5), "last": (0.0, 0.5)}) == "last"  # full tie: the later checkpoint
    assert choose({"best": (0.0, 0.6), "last": (0.0, 0.5)}) == "best"  # P tied: CSI1 decides
    assert choose({"best": (0.2, 0.1), "last": (0.1, 0.9)}) == "best"  # P first
    assert choose({"last": (0.1, 0.2)}) == "last"


def test_resume_with_zero_steps_only_redoes_the_final_choice(root_factory, tmp_path):
    """configs/train/b0_reselect.toml: max_steps = 0 resumes a finished (or time-capped) run without training."""
    cfg, reader, weights = setup(root_factory, tmp_path, max_steps=40)
    run(cfg, reader, weights, tmp_path)
    n_train = sum("loss" in r for r in records(tmp_path))
    cfg.max_steps = 0
    selected = run(cfg, reader, weights, tmp_path)
    assert selected["steps"] == 40 and sum("loss" in r for r in records(tmp_path)) == n_train
    assert "val_csi1" in json.loads((tmp_path / "runs" / "tiny" / "selected.json").read_text())


def test_last_checkpoint_is_saved_between_validations(root_factory, tmp_path):
    """A crash loses at most ckpt_every steps (not a whole val_every hour); saves are atomic (no .tmp left)."""
    cfg, reader, weights = setup(root_factory, tmp_path, max_steps=30, ckpt_every=10)
    cfg.val_every = 1000
    with pytest.raises(FloatingPointError):
        run(cfg, reader, weights, tmp_path, model=Tiny(cfg, poison_at=25))
    out = tmp_path / "runs" / "tiny"
    assert torch.load(out / "ckpt_last.pt", weights_only=False)["step"] == 20
    assert not list(out.glob("*.tmp"))


def test_seed_fixes_the_initial_weights(monkeypatch):
    """`nhabe train` seeds torch before building the model: the same seed gives the same initial weights."""
    from nhabe.__main__ import build_model

    cfg = TrainConfig(run="tiny", model="model_b", seed=3, model_args={"hid_s": 8, "hid_t": 16, "n_s": 2, "n_t": 2})
    torch.manual_seed(123)
    a = build_model(cfg)
    torch.manual_seed(456)
    b = build_model(cfg)
    for (k, va), vb in zip(a.state_dict().items(), b.state_dict().values(), strict=True):
        torch.testing.assert_close(va, vb, msg=k)


@pytest.mark.parametrize(("top", "args"), [(True, False), (False, True)])
def test_velocity_flags_must_agree(top, args):
    """C needs both: TrainConfig.velocity feeds batch["vel"], model_args.velocity builds the 13 inputs (D-52)."""
    from nhabe.__main__ import build_model

    cfg = TrainConfig(run="c", model="model_b", velocity=top,
                      model_args={"velocity": args, "hid_s": 8, "hid_t": 16, "n_s": 2, "n_t": 2})
    with pytest.raises(ValueError, match="velocity"):
        build_model(cfg)


class IndepOnly(Tiny):
    select_split = "val_indep"  # as STLDM (D-41): scored on *_indep only, so chosen there too


@pytest.mark.parametrize(("make", "split", "n"), [(Tiny, "val", len(CASES)), (IndepOnly, "val_indep", 1)])
def test_final_choice_runs_on_the_model_select_split(root_factory, tmp_path, monkeypatch, make, split, n):
    import nhabe.train.loop as loop

    calls, real = [], loop.validate
    monkeypatch.setattr(loop, "validate", lambda m, r, ids, name: calls.append((name, len(ids))) or real(m, r, ids,
                                                                                                         name))
    cfg, reader, weights = setup(root_factory, tmp_path, max_steps=10)
    selected = run(cfg, reader, weights, tmp_path, model=make(cfg))
    assert selected["select_split"] == split and set(selected["val_P"]) == {"last"}
    assert calls[-1] == (split, n)  # the final choice, after the periodic val_indep passes


def test_validation_frees_the_cuda_cache_before_and_after_scoring(root_factory, tmp_path, monkeypatch):
    # 02/11: freed only before, the 512² forecasts' cache stayed and pushed the next training steps of the 6 GB
    # laptop into shared memory (3.9 -> 12 s/it); both calls are needed
    import nhabe.train.loop as loop
    from nhabe.eval.contingency import THRESHOLDS

    order = []

    class Daily:
        def total(self):
            return np.ones((20, len(THRESHOLDS), 4))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: order.append("free"))
    monkeypatch.setattr(loop, "score_cases", lambda *a, **k: order.append("score") or Daily())
    cfg, reader, _ = setup(root_factory, tmp_path)
    model = Tiny(cfg)
    validate(model, reader, list(CASES), "val")
    assert order == ["free", "score", "free"] and model.training
