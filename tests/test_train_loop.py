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
from nhabe.train.loop import train, validate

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
