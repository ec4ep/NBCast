"""`python -m nhabe eval <config>` end to end on a synthetic radar root (TASKS M0-07)."""

from __future__ import annotations

import json
import shutil
import uuid

from nhabe.__main__ import main
from nhabe.data.splits import write_manifest
from nhabe.paths import REPO

CASES = ("202108011200", "202108021200")


def test_eval_persistence_writes_results(root_factory, tmp_path):
    root = root_factory(tmp_path / "data", event_ids=CASES)
    manifest = tmp_path / "manifest.json"
    write_manifest(root, manifest, source="events")
    out = REPO / "runs" / f"_pytest_cli_{uuid.uuid4().hex[:8]}"
    cfg = tmp_path / "persistence_val.toml"
    cfg.write_text(f'model = "persistence"\nsplit = "val"\nroot = "{root}"\nmanifest = "{manifest}"\n'
                   f'clutter_dir = ""\nregion_side = 64\nout = "{out}"\n')
    try:
        main(["eval", str(cfg)])
        metrics = json.loads((out / "metrics.json").read_text())
        meta = json.loads((out / "meta.json").read_text())
        assert metrics["n_cases"] == 2 and metrics["model"] == "persistence"
        assert 0.0 <= metrics["P"] <= 1.0
        assert len(meta["split_manifest"]) == 64 and meta["clutter"] == "none" and len(meta["cases"]) == 64
        assert (out / "daily_counts.npz").exists()
    finally:
        shutil.rmtree(out, ignore_errors=True)


def _config(root_factory, tmp_path, extra: str = "") -> tuple:
    root = root_factory(tmp_path / "data", event_ids=CASES)
    manifest = tmp_path / "manifest.json"
    write_manifest(root, manifest, source="events")
    out = REPO / "runs" / f"_pytest_cli_{uuid.uuid4().hex[:8]}"
    cfg = tmp_path / "c.toml"
    cfg.write_text(f'model = "persistence"\nsplit = "val"\nroot = "{root}"\nmanifest = "{manifest}"\n'
                   f'clutter_dir = ""\nregion_side = 64\nout = "{out}"\n{extra}')
    return cfg, out


def test_limited_run_never_lands_where_the_full_run_lives(root_factory, tmp_path):
    """A smoke with `limit` must not overwrite runs/eval/<model>/<split>, which test P_QM fits its map on (D-30)."""
    cfg, out = _config(root_factory, tmp_path, "limit = 1\n")
    limited = out.with_name(out.name + "_limit1")
    try:
        main(["eval", str(cfg)])
        assert not out.exists() and json.loads((limited / "meta.json").read_text())["limit"] == 1
    finally:
        shutil.rmtree(limited, ignore_errors=True)


def test_model_identity_hashes_every_checkpoint_of_an_ensemble(tmp_path):
    """B4-ens (D-58): its model_id (test P_QM map, C13 pairing) changes when any one member's checkpoint changes."""
    from types import SimpleNamespace

    from nhabe.__main__ import _model_id

    paths = [tmp_path / f"c{i}.pt" for i in range(3)]
    for i, p in enumerate(paths):
        p.write_bytes(bytes([i]))
    cfg = {"model": "model_b_ens", "split": "val"}
    ens = SimpleNamespace(checkpoint=None, checkpoints=paths)
    before = _model_id(cfg, ens)
    paths[2].write_bytes(b"other")
    assert _model_id(cfg, ens) != before
    assert _model_id(cfg, SimpleNamespace(checkpoint=paths[0])) != _model_id(cfg, ens)


def test_model_identity_and_groups_are_recorded(root_factory, tmp_path):
    groups = tmp_path / "stages.json"
    groups.write_text(json.dumps({"split": "val", "stages": {CASES[0]: "growth", CASES[1]: "decay"}}))
    cfg, out = _config(root_factory, tmp_path, f'groups = "{groups}"\n')
    try:
        main(["eval", str(cfg)])
        meta = json.loads((out / "meta.json").read_text())
        metrics = json.loads((out / "metrics.json").read_text())
        assert len(meta["model_id"]) == 64 and meta["limit"] is None
        assert set(metrics["by_group"]) == {"growth", "decay"}
    finally:
        shutil.rmtree(out, ignore_errors=True)
