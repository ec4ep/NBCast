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
