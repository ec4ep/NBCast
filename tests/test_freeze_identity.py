"""Freezing a seed ensemble, and recognising a frozen test run's val run although the frozen config pins checkpoints."""

from __future__ import annotations

import hashlib
import json

import pytest

from nhabe.eval.freeze import FreezeError, freeze_config, verify_checkpoints
from nhabe.eval.provenance import frozen_matches_val, model_identity


def test_identity_ignores_where_and_how_but_not_which_weights():
    a = {"model": "model_b", "train_config": "t.toml", "ckpt": "selected", "split": "val", "out": "x", "workers": 3}
    b = a | {"split": "test", "out": "y", "workers": 1, "frozen": True}
    assert model_identity(a, "s1") == model_identity(b, "s1") != model_identity(a, "s2")


def test_frozen_single_and_ensemble_runs_match_their_val_runs_only_with_the_same_weights():
    val = {"model": "model_b", "train_config": "t.toml", "ckpt": "selected"}
    test = val | {"ckpt": "runs/r/ckpt_best.pt", "ckpt_sha256": "s1", "frozen": True, "split": "test"}
    assert frozen_matches_val(test, val, model_identity(test, "s1"), model_identity(val, "s1"))
    assert not frozen_matches_val(test, val, model_identity(test, "s1"), model_identity(val, "other"))
    assert not frozen_matches_val(test | {"frozen": False}, val, model_identity(test, "s1"), model_identity(val, "s1"))
    ens = {"model": "model_b_ens", "train_configs": ["a", "b"], "ckpts": ["ra", "rb"]}
    fz = ens | {"ckpt_sha256s": ["x", "y"], "frozen": True}
    assert frozen_matches_val(fz, ens, model_identity(fz, checkpoints_sha256=["x", "y"]),
                              model_identity(ens, checkpoints_sha256=["x", "y"]))


def test_ensemble_freeze_pins_every_member_and_verification_catches_a_changed_one(tmp_path):
    (tmp_path / "configs").mkdir()
    ckpts = []
    for i in range(2):
        (tmp_path / "runs" / f"r{i}").mkdir(parents=True)
        (tmp_path / "runs" / f"r{i}" / "ckpt_last.pt").write_bytes(bytes([i]) * 10)
        ckpts.append(f"runs/r{i}/ckpt_last.pt")
    val = tmp_path / "configs" / "ens_val.toml"
    val.write_text('model = "model_b_ens"\nsplit = "val"\ntrain_configs = ["a.toml", "b.toml"]\n'
                   f'ckpts = {json.dumps(ckpts)}\nout = "runs/eval/ens/val"\n')
    paths = freeze_config(val, tmp_path / "test", repo=tmp_path)
    import tomlkit

    cfg = tomlkit.parse(paths[0].read_text()).unwrap()
    assert cfg["frozen"] and cfg["ckpts"] == ckpts
    assert cfg["ckpt_sha256s"] == [hashlib.sha256(bytes([i]) * 10).hexdigest() for i in range(2)]
    verify_checkpoints(cfg, [tmp_path / c for c in ckpts])
    (tmp_path / ckpts[1]).write_bytes(b"changed")
    with pytest.raises(FreezeError):
        verify_checkpoints(cfg, [tmp_path / c for c in ckpts])


def test_an_untrained_model_whose_val_run_predates_model_id_is_matched_by_its_config():
    val = {"model": "sprog", "n_cascade": 6, "split": "val"}
    test = val | {"split": "test", "frozen": True}
    assert frozen_matches_val(test, val, model_identity(test), None)
    assert not frozen_matches_val(test, val | {"n_cascade": 8}, model_identity(test), None)
    trained = {"model": "model_b", "train_config": "t.toml", "ckpt": "x", "ckpt_sha256": "s", "frozen": True}
    assert not frozen_matches_val(trained, trained, model_identity(trained, "s"), None)
