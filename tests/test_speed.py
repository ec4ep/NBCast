"""Speed report (S8): timing loop, summary keys, parameter count, output path."""

from pathlib import Path

import pytest
import torch

from nhabe.eval.speed import n_parameters, speed_path, summary, time_forecaster


def test_time_forecaster_warms_up_then_times():
    calls = []
    ticks = iter(range(100))
    times = time_forecaster(lambda: calls.append(1), repeats=3, warmup=2, clock=lambda: next(ticks))
    assert len(calls) == 5 and times == [1, 1, 1]


def test_summary_keys_for_deterministic_and_ensemble():
    det = summary([1.0, 2.0, 3.0, 4.0], 1)
    assert det == {"s_per_forecast_median": 2.5, "s_per_forecast_iqr": [1.75, 3.25], "n_members": 1,
                   "s_per_member_median": None}
    ens = summary([8.0, 8.0], 8)
    assert ens["s_per_member_median"] == pytest.approx(1.0)


def test_n_parameters():
    class F:
        model = torch.nn.Linear(3, 2)

    class G:
        pass

    assert n_parameters(F()) == 8 and n_parameters(G()) is None


def test_speed_path_is_next_to_the_split_directory():
    repo = Path("/r")
    assert speed_path({"model": "lk", "split": "val", "out": "runs/eval/lk_b10/val"}, repo) == \
        repo / "runs/eval/lk_b10/speed.json"
    assert speed_path({"model": "persistence", "split": "val"}, repo) == repo / "runs/eval/persistence/speed.json"
