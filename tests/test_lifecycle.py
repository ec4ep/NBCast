"""Life-cycle stages of SPEC §7.6 (M4-03) on synthetic areas and fields."""

import numpy as np
import pytest

from nhabe.data.masks import dbz_to_rain
from nhabe.eval.lifecycle import case_areas, echo_area, stage, stages_for

STRONG = dbz_to_rain(35.0) + 0.1


@pytest.mark.parametrize("a_in, a_out, want", [
    (0.0, 0.003, "initiation"),      # no convection before, 0.3 % after
    (0.0004, 0.0025, "initiation"),
    (0.0004, 0.0015, "growth"),      # below the initiation bar, but (0.0015+ε)/(0.0004+ε) = 2.2
    (0.01, 0.016, "growth"),
    (0.01, 0.006, "decay"),
    (0.01, 0.012, "steady"),
    (0.0, 0.0, "steady"),            # dry stays steady thanks to ε
    (0.0, 0.0004, "growth"),         # 0.04 % from nothing: (0.0009)/(0.0005) = 1.8, below the initiation bar
    (0.0, 0.0002, "steady"),         # 0.02 %: (0.0007)/(0.0005) = 1.4
])
def test_stage_rules(a_in, a_out, want):
    assert stage(a_in, a_out) == want


def test_echo_area_uses_central_region_coverage_and_clutter():
    rain = np.zeros((512, 512), np.float32)
    rain[200:210, 200:210] = STRONG  # 100 px inside the central 240 km square (rows/cols 136:376)
    rain[0:50, 0:50] = STRONG  # outside the region: ignored
    assert echo_area(rain) == pytest.approx(100 / 240**2)
    rain[136:186, :] = np.nan  # no coverage shrinks the denominator
    assert echo_area(rain) == pytest.approx(100 / (190 * 240))
    clutter = np.zeros((512, 512), bool)
    clutter[200:205, 200:210] = True
    assert echo_area(rain, clutter) == pytest.approx(50 / (190 * 240 - 50))
    assert np.isnan(echo_area(np.full((512, 512), np.nan, np.float32)))


def test_case_areas_use_last_three_inputs_and_first_twelve_targets():
    a = np.arange(29, dtype=float)
    assert case_areas(a) == (7.0, 14.5)  # mean(6, 7, 8), mean(9 … 20)
    a[6] = np.nan
    assert case_areas(a)[0] == 7.5


def test_stages_for_reads_each_frame_once(root_factory, tmp_path, monkeypatch):
    import nhabe.data.reader as reader

    root = root_factory(tmp_path / "d", ("202108051200", "202108051230"), size=512)
    calls = []
    real = reader.read_png
    monkeypatch.setattr(reader, "read_png", lambda p: calls.append(p) or real(p))
    st = stages_for(root, ["202108051200", "202108051230"])
    assert set(st.values()) <= {"initiation", "growth", "decay", "steady"}
    assert len(calls) == len(set(calls)) == 15 + 3  # the second case shifts the 15 frames used by 3
