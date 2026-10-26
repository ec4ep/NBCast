"""Showcase selection, stored forecasts and figures (SPEC §4)."""

import numpy as np

from nhabe.eval.showcase import (
    case_figure,
    export,
    load_forecast,
    rapsd_figure,
    rapsd_spectra,
    save_forecast,
    select,
)


def test_selection_takes_top_cases_without_overlap_then_seeded_random():
    ids = [f"202108{d:02d}{h:02d}00" for d in range(5, 15) for h in (0, 1, 6, 12, 18)]
    scores = {e: float(e[-4:-2] == "01") + int(e[6:8]) / 100 for e in ids}  # hour 01 cases score highest
    out = select(ids, scores, n_top=4, n_random=3, seed=0)
    assert out["top"] == ["202108140100", "202108130100", "202108120100", "202108110100"]
    assert all(e not in out["top"] for e in out["random"]) and len(out["random"]) == 3
    assert out == select(ids, scores, n_top=4, n_random=3, seed=0)
    starts = sorted(out["top"] + out["random"])
    assert "202108140000" not in starts  # one hour from a top case: shares frames


def test_forecast_file_round_trip(tmp_path):
    members = np.random.default_rng(0).gamma(0.5, 4, (8, 20, 16, 16)).astype(np.float32)
    save_forecast(tmp_path / "m" / "c.npz", members, members.mean(0), keep_members=2)
    z = load_forecast(tmp_path / "m" / "c.npz")
    assert z["members"].shape == (2, 20, 16, 16) and z["n_members"] == 8
    assert np.abs(z["pmm"] - members.mean(0)).max() <= 0.05 + 1e-5


def test_export_with_persistence(tmp_path, root_factory):
    root = root_factory(tmp_path / "data", ("202108011200",), size=512)
    paths = export({"model": "persistence", "root": str(root)}, ["202108011200"], tmp_path / "pred")
    z = load_forecast(paths[0])
    assert paths[0].parent.name == "persistence" and z["pmm"].shape == (20, 512, 512) and z["n_members"] == 1


def test_figures_are_written(tmp_path):
    rng = np.random.default_rng(1)
    obs = rng.gamma(0.4, 5, (20, 256, 256)).astype(np.float32)
    obs[:, :10] = np.nan
    fc = {"persistence": np.repeat(obs[:1], 20, axis=0), "lk_b10": obs * 0.9}
    case_figure(obs, fc, tmp_path / "case.png", "case test")
    valid = ~np.isnan(obs)
    ratios = {}
    for m, f in fc.items():
        p, o = rapsd_spectra(obs, f, valid, (3, 6))
        ratios[m] = p / o
    assert ratios["lk_b10"].shape == (2, 128)
    np.testing.assert_allclose(ratios["lk_b10"][:, 1:], 0.81, rtol=1e-6)  # power scales with the square
    rapsd_figure(ratios, (3, 6), tmp_path / "rapsd.png", 256)
    assert (tmp_path / "case.png").stat().st_size > 10_000 and (tmp_path / "rapsd.png").stat().st_size > 10_000
