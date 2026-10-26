"""CD2 velocity decoding and shear features (M4-01): signs on synthetic convergence and rotation, fold safety."""

import csv

import numpy as np
import pytest

from nhabe.data.catalog import EventWindow
from nhabe.data.velocity import (
    NYQUIST,
    VEL_STREAM,
    VelocityReader,
    coverage,
    decode_vel,
    encode_vel,
    geometry,
    phase,
    shear,
    velocity_channels,
    velocity_subset,
    wrap,
)

N = 256
X0, Y0 = 0.0, 50.0  # feature centred 50 km north of the radar
CI, CJ = int(N / 2 - Y0 - 0.5), int(X0 + N / 2 - 0.5)  # its pixel (row, col)


def radial(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    g = geometry(N)
    return ((u * g["x"] + v * g["y"]) / g["r"]).astype(np.float32)


def vortex(omega: float) -> np.ndarray:  # solid-body, counter-clockwise for omega > 0 (m/s per km)
    g = geometry(N)
    return radial(-omega * (g["y"] - Y0), omega * (g["x"] - X0))


def sink(c: float) -> np.ndarray:  # convergence towards the feature centre for c > 0
    g = geometry(N)
    return radial(-c * (g["x"] - X0), -c * (g["y"] - Y0))


def test_codec_matches_radar_prep_rule():
    v = np.array([np.nan, -15.8, 0.0, 0.004, 31.6], np.float32)
    code = encode_vel(v)
    assert code[0] == 0 and code[2] == 10000
    back = decode_vel(code)
    assert np.isnan(back[0]) and np.allclose(back[1:], v[1:], atol=0.005)


def test_wrap():
    assert np.allclose(wrap(np.array([0.0, 20.0, -20.0, 31.0]), 15.8), [0.0, -11.6, 11.6, -0.6])


def test_phase_is_fold_invariant_and_marks_no_echo():
    v = np.array([0.0, 7.9, 15.8, -15.8, 20.0, np.nan], np.float32)
    s1, c1 = phase(v, 15.8)
    s2, c2 = phase(wrap(v, 15.8), 15.8)
    assert np.allclose(s1, s2, atol=1e-5) and np.allclose(c1, c2, atol=1e-5)
    assert (s1[0], c1[0]) == (0.0, 1.0) and (s1[-1], c1[-1]) == (0.0, 0.0)
    assert np.allclose([s1[1], c1[1]], [1.0, 0.0], atol=1e-3)  # Vn / 2 -> quarter turn
    assert np.allclose(phase(np.array([15.8]), 31.6)[0], 1.0)  # same v, other Nyquist -> other phase


def test_geometry_orientation():
    g = geometry(N)
    assert g["y"][0, 0] > 0 > g["y"][-1, 0] and g["x"][0, 0] < 0 < g["x"][0, -1]  # row 0 north, col 0 west
    ex, ey = g["ephi"]
    assert ex[CI, CJ] > 0.99 and abs(ey[CI, CJ]) < 0.02  # clockwise from north = towards east


def test_rotation_sign():
    dr, daz = shear(vortex(0.5), 31.6, sigma=0)
    assert daz[CI, CJ] == pytest.approx(0.5, abs=0.02)  # cyclonic -> positive azimuthal shear = omega
    assert abs(dr[CI, CJ]) < 0.02
    assert shear(vortex(-0.5), 31.6, sigma=0)[1][CI, CJ] == pytest.approx(-0.5, abs=0.02)


def test_convergence_sign():
    dr, daz = shear(sink(0.3), 31.6, sigma=0)
    assert dr[CI, CJ] == pytest.approx(-0.3, abs=0.02) and abs(daz[CI, CJ]) < 0.02
    assert shear(sink(-0.3), 31.6, sigma=1.5)[0][CI, CJ] == pytest.approx(0.3, abs=0.02)  # divergence


def test_shear_is_fold_safe():
    v = vortex(0.4) + 12.0 * (geometry(N)["r"] < 200)  # background outflow pushes |v| past 15.8 m/s
    folded = wrap(v, NYQUIST["PPI"]).astype(np.float32)
    assert np.abs(v).max() > 15.8 and not np.allclose(folded, v)
    # exact wherever neighbouring true velocities differ by < Vn; that fails only right at the radar, where this
    # synthetic wind (20 m/s at the radar site) flips the sign of Vr across one pixel
    far = geometry(N)["r"] > 20
    for a, b in zip(shear(v.astype(np.float32), 100.0), shear(folded, NYQUIST["PPI"]), strict=True):
        inner = ~np.isnan(a) & ~np.isnan(b) & far
        assert inner.sum() > 50_000 and np.allclose(a[inner], b[inner], atol=1e-3)


def test_shear_keeps_no_echo_as_nan():
    v = vortex(0.3)
    v[:, : N // 2] = np.nan
    dr, daz = shear(v, 31.6)
    assert np.isnan(dr[:, :100]).all() and np.isfinite(daz[CI, CJ + 20])


def _vel_root(root, event_id, kind="PPI", size=N):
    import cv2

    ev = EventWindow.from_id(event_id)
    rows = []
    for s in ev.slots[6:9]:
        rel = f"frames/{VEL_STREAM}/{s[:8]}/{s}.png"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        v = wrap(vortex(0.4) + 10.0, NYQUIST[kind]).astype(np.float32)
        v[~coverage(size, 120)] = np.nan
        assert cv2.imwrite(str(root / rel), encode_vel(v))
        rows.append({"slot": s, "png": rel, "kind": kind})
    with open(root / "index" / f"{VEL_STREAM}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_reader_channels_and_subset(tmp_path, root_factory):
    import json

    root = root_factory(tmp_path / "data", ("202108051200", "202108061200"), size=N)
    _vel_root(root, "202108051200")
    reader = VelocityReader(root)
    assert reader.has("202108051200") and not reader.has("202108061200")
    va = reader.load("202108051200")
    assert va.vr.shape == (3, N, N) and np.allclose(va.nyquist, 15.8)
    assert va.daz[2, CI, CJ] == pytest.approx(0.4, abs=0.03)  # recovered through the fold
    ch = velocity_channels(va)
    assert ch.shape == (13, N, N) and ch.dtype == np.float32 and np.isfinite(ch).all()
    s_, c_ = phase(vortex(0.4) + 10.0, 15.8)  # the unfolded field the frames were folded from
    inside = coverage(N, 120)
    assert np.allclose(ch[8][inside], s_[inside], atol=1e-3) and np.allclose(ch[9][inside], c_[inside], atol=1e-3)
    assert not ch[8:10, ~inside].any()  # no echo -> (0, 0)
    assert np.array_equal(ch[-1] > 0, coverage(N, 120))
    with pytest.raises(KeyError):
        reader.load("202108061200")

    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"stream": "NHB_CD1_hyb", "source": "cases", "train": ["202108051200",
                        "202108061200"], "val": [], "test": [], "val_indep": [], "test_indep": []}))
    sub = velocity_subset(manifest, root)
    assert sub["train"] == ["202108051200"] and sub["counts"]["train"] == 1 and set(sub["sha256"]) == {
        "manifest", "velocity_index.csv"}


def test_reader_rejects_unexpected_nyquist(tmp_path, root_factory):
    root = root_factory(tmp_path / "data", ("202108051200",), size=N)
    _vel_root(root, "202108051200", kind="RAW")  # |v| up to 31.6 is fine for RAW
    VelocityReader(root).load("202108051200")
    p = root / "index" / f"{VEL_STREAM}.csv"
    p.write_text(p.read_text().replace(",RAW", ",PPI"))
    import cv2

    reader = VelocityReader(root)
    for row in reader.index.values():  # unfolded values above 15.8 m/s cannot come from a PPI product
        cv2.imwrite(str(root / row["png"]), encode_vel(np.full((N, N), 25.0, np.float32)))
    with pytest.raises(ValueError, match="Nyquist"):
        reader.load("202108051200")


def test_velocity_crops_cut_the_same_window(tmp_path, root_factory):
    import json

    from nhabe.data.reader import EventReader
    from nhabe.data.sampler import SamplerConfig, WeightedCrops
    from nhabe.data.velocity import VelocityCrops, velocity_input, velocity_windows

    ids = ["202108051200", "202108061200"]
    root = root_factory(tmp_path / "data", tuple(ids), size=N)
    _vel_root(root, ids[0])
    subset = tmp_path / "vel.json"
    subset.write_text(json.dumps({"train": [ids[0]]}))
    q = np.arange(2 * 7 * 7, dtype=np.float32).reshape(2, 7, 7)
    vids, vq = velocity_windows(ids, q, subset)
    assert vids == [ids[0]] and np.array_equal(vq, q[:1])
    cfg = SamplerConfig(crop=64, stride=32)
    reader = EventReader(root)
    ds = VelocityCrops(WeightedCrops(reader, vids, vq, "train", cfg=cfg), VelocityReader(root))
    assert len(ds) == 49 and np.array_equal(ds.sample_weights, vq.reshape(-1))
    item = ds[30]
    r0, c0 = item["origin"]
    full = velocity_input(VelocityReader(root), ids[0])
    assert item["vel"].shape == (13, 64, 64) and np.array_equal(item["vel"], full[:, r0:r0 + 64, c0:c0 + 64])
    assert item["x"].shape == (9, 64, 64)
    with pytest.raises(ValueError, match="no velocity"):
        VelocityCrops(WeightedCrops(reader, ids, q, "train", cfg=cfg), VelocityReader(root))
