"""End-to-end `python -m nhabe.data` on a synthetic 512² root: split, clutter, sampler, monthly."""

import json
import sys

import numpy as np
import pytest

import nhabe.data.__main__ as cli
from nhabe.data.masks import load_clutter
from nhabe.data.sampler import load_weights, select_days

VAL, TRAIN = "202108011200", "202108051200"  # 1 Aug is a val day, 5 Aug a train day


@pytest.fixture
def repo(tmp_path, monkeypatch, root_factory):
    root = root_factory(tmp_path / "data", (VAL, TRAIN), size=512, cov20={VAL: 0.001})
    repo = tmp_path / "repo"
    monkeypatch.setattr(cli, "REPO", repo)
    monkeypatch.setattr(cli, "CLUTTER", repo / "meta" / "clutter")
    return root, repo


def run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["python -m nhabe.data", *map(str, argv)])
    cli.main()


def test_pipeline(repo, monkeypatch, capsys):
    root, repo_dir = repo
    with pytest.raises(SystemExit, match="counts differ"):  # the synthetic root is not the agreed dataset
        run(monkeypatch, "split", root)
    manifest = json.loads((repo_dir / "meta/splits/NHB_CD1_hyb.json").read_text())
    assert manifest["source"] == "cases" and manifest["val"] == [VAL] and TRAIN in manifest["train"]
    with pytest.raises(SystemExit, match="frozen"):
        run(monkeypatch, "split", root)

    run(monkeypatch, "clutter-stats", root, "--workers", 2)
    assert "29 train frames" in capsys.readouterr().out
    with pytest.raises(ValueError, match="no reference pixels"):  # 29 frames < 100 echoes per pixel
        run(monkeypatch, "clutter", root)
    run(monkeypatch, "clutter", root, "--max-dbz-std", "none")
    meta = json.loads((repo_dir / "meta/clutter/clutter.json").read_text())
    assert meta["n_pixels"] == 0 and meta["max_dbz_std_rule"] == "not applied"
    assert meta["diagnostic_dry_val"]["pairs"] == 29 - 6  # val frames 1 h apart, both dry
    assert not load_clutter(repo_dir / "meta/clutter").any()
    assert (repo_dir / "meta/clutter/clutter_report.png").stat().st_size > 0
    run(monkeypatch, "clutter", root, "--max-dbz-std", "4.5")

    run(monkeypatch, "sampler", root, "--workers", 2)
    ids, q, _ = load_weights(repo_dir / "meta/sampler")
    assert ids == manifest["train"] and q.shape == (len(ids), 9, 9) and (q > 2e-4).all()
    assert select_days(ids, 1.0) == ids

    run(monkeypatch, "monthly", root)
    monthly = json.loads((repo_dir / "meta/monthly/NHB_CD1_hyb.json").read_text())
    assert monthly["months"]["2021-08"]["frames"] == 58 and "rule" in monthly["flags"]
    assert np.isfinite(monthly["months"]["2021-08"]["max_dbz_p50"])
