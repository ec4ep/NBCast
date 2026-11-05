"""Mixture of models scored as one ensemble (D-60): equal weight per model, mixed exceedance probabilities."""

from __future__ import annotations

import numpy as np
import pytest

from nhabe.eval.ensemble import exceedance_probability
from nhabe.forecasters.mix import ModelMix

THR = (5.0, 10.0, 20.0)


class Det:
    """A deterministic model with an exceedance head (as B4)."""

    n_members, name, exceedance_thresholds, checkpoint = 1, "det", THR, "det.pt"

    def predict(self, x, *, event_id, seed):
        self.exceedance_probs = np.full((3, 20, 4, 4), 0.2, np.float32)
        return np.full((1, 20, 4, 4), 8.0, np.float32)


class Ens:
    """A 4-member ensemble without a head (as NowcastNet-FT)."""

    n_members, name, exceedance_thresholds, exceedance_probs, checkpoint = 4, "ens", None, None, "ens.pt"

    def predict(self, x, *, event_id, seed):
        return np.stack([np.full((20, 4, 4), v, np.float32) for v in (2.0, 6.0, 12.0, 30.0)])


def test_mix_weighs_every_model_equally_and_averages_the_probabilities():
    mix = ModelMix([Det(), Ens()], "mix", thresholds=THR)
    assert mix.n_members == 8 and mix.exceedance_thresholds == THR
    y = mix.predict(np.zeros((9, 4, 4), np.float32), event_id="c", seed=0)
    assert y.shape == (8, 20, 4, 4)
    np.testing.assert_array_equal(y[:4], 8.0)  # the deterministic member, repeated to the ensemble's size
    np.testing.assert_array_equal(y[4:], Ens().predict(None, event_id="c", seed=0))
    frac = exceedance_probability(Ens().predict(None, event_id="c", seed=0), THR).transpose(1, 0, 2, 3)
    np.testing.assert_allclose(mix.exceedance_probs, (0.2 + frac) / 2, rtol=1e-6)
    assert mix.exceedance_probs.shape == (3, 20, 4, 4)
    assert mix.checkpoint is None and mix.checkpoints == ["det.pt", "ens.pt"]


def test_mix_needs_two_models():
    with pytest.raises(ValueError, match="at least 2"):
        ModelMix([Det()], "mix")


def test_mix_is_built_from_member_eval_configs(tmp_path):
    """`nhabe eval` builds each member from its own eval TOML, without its split / out (MODELS["mix"])."""
    from nhabe.__main__ import MODELS

    for k in ("a", "b"):
        (tmp_path / f"{k}.toml").write_text(f'model = "persistence"\nsplit = "val"\nout = "runs/eval/{k}/val"\n')
    mix = MODELS["mix"]({"model": "mix", "members": [str(tmp_path / "a.toml"), str(tmp_path / "b.toml")],
                         "name": "pp"})
    assert mix.name == "pp" and mix.n_members == 2
    x = np.random.default_rng(0).random((9, 8, 8), dtype=np.float32)
    np.testing.assert_array_equal(mix.predict(x, event_id="c", seed=0), np.stack([x[-1]] * 20)[None].repeat(2, 0))
