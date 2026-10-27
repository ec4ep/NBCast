"""Freezing for the single test scoring (TASKS F-01, D-31): test configs are generated from the val configs with the
checkpoint pinned by path and sha256, and a frozen eval refuses a checkpoint whose bytes changed."""

from __future__ import annotations

import hashlib
import json

import pytest
import tomlkit

from nhabe.eval.freeze import FreezeError, freeze_config, verify_checkpoint


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_baseline_val_config_becomes_test_configs(tmp_path):
    val = write(tmp_path / "configs/eval/lk_b10_val.toml",
                'model = "lk"\nsplit = "val"\nbuffer_mask = 10\nout = "runs/eval/lk_b10/val"\n')
    paths = freeze_config(val, tmp_path / "configs/eval/test", repo=tmp_path)
    cfgs = {p.name: tomlkit.parse(p.read_text()).unwrap() for p in paths}
    assert set(cfgs) == {"lk_b10_test.toml", "lk_b10_test_indep.toml"}
    t = cfgs["lk_b10_test.toml"]
    assert t == {"model": "lk", "split": "test", "buffer_mask": 10, "out": "runs/eval/lk_b10/test", "frozen": True}
    assert cfgs["lk_b10_test_indep.toml"]["out"] == "runs/eval/lk_b10/test_indep"


def test_indep_only_model_gets_the_test_indep_config_alone(tmp_path):
    val = write(tmp_path / "configs/eval/steps_c6_ar1_m8_val_indep.toml",
                'model = "steps"\nsplit = "val_indep"\nn_members = 8\nout = "runs/eval/steps_c6_ar1_m8/val_indep"\n')
    [path] = freeze_config(val, tmp_path / "configs/eval/test", repo=tmp_path)
    assert path.name == "steps_c6_ar1_m8_test_indep.toml"
    assert tomlkit.parse(path.read_text()).unwrap() == {"model": "steps", "split": "test_indep", "n_members": 8,
                                                        "out": "runs/eval/steps_c6_ar1_m8/test_indep",
                                                        "frozen": True}


def test_only_full_val_configs_are_frozen(tmp_path):
    for i, body in enumerate(('split = "test"\n', 'split = "val"\nlimit = 10\n', 'split = "val_events"\n')):
        val = write(tmp_path / f"configs/eval/m{i}_val.toml", f'model = "lk"\n{body}')
        with pytest.raises(FreezeError):
            freeze_config(val, tmp_path / "configs/eval/test", repo=tmp_path)


def test_trained_model_checkpoint_is_pinned(tmp_path):
    run = tmp_path / "runs/b4"
    write(run / "selected.json", json.dumps({"chosen": "best"}))
    (run / "ckpt_best.pt").write_bytes(b"weights")
    write(tmp_path / "configs/train/b4.toml", 'run = "b4"\nmodel = "model_b"\n')
    val = write(tmp_path / "configs/eval/b4_val.toml", 'model = "model_b"\nsplit = "val"\n'
                'train_config = "configs/train/b4.toml"\nckpt = "selected"\nout = "runs/eval/b4/val"\n'
                'groups = "runs/lifecycle/val.json"\n')
    t = tomlkit.parse(freeze_config(val, tmp_path / "out", repo=tmp_path)[0].read_text()).unwrap()
    assert t["ckpt"] == "runs/b4/ckpt_best.pt"
    assert t["ckpt_sha256"] == hashlib.sha256(b"weights").hexdigest()
    assert t["groups"] == "runs/lifecycle/test.json" and t["frozen"] is True


def test_frozen_eval_refuses_a_changed_checkpoint(tmp_path):
    ckpt = tmp_path / "ckpt.pt"
    ckpt.write_bytes(b"weights")
    good = hashlib.sha256(b"weights").hexdigest()
    verify_checkpoint({"frozen": True, "ckpt_sha256": good}, ckpt)
    ckpt.write_bytes(b"retrained")
    with pytest.raises(FreezeError):
        verify_checkpoint({"frozen": True, "ckpt_sha256": good}, ckpt)
    with pytest.raises(FreezeError):  # a frozen trained model must say which bytes it is
        verify_checkpoint({"frozen": True}, ckpt)
    verify_checkpoint({"frozen": False}, ckpt)  # val runs are not pinned


def test_freeze_refuses_anything_but_a_val_config(tmp_path):
    cfg = write(tmp_path / "c.toml", 'model = "lk"\nsplit = "test"\nout = "runs/eval/lk/test"\n')
    with pytest.raises(FreezeError):
        freeze_config(cfg, tmp_path / "out", repo=tmp_path)
