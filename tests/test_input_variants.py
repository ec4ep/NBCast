"""Input variants (M0-13): LK on the PPI input, blocked sector = no data; truth, masks and the inner model unchanged."""

import pickle

import numpy as np
import pytest

from nhabe.data.reader import EventReader
from nhabe.forecasters.input_variants import PpiInput

E = "202108011200"


class Spy:
    name, n_members, cpu_parallel = "spy", 1, True

    def predict(self, x, *, event_id, seed):
        self.seen = x
        return np.nan_to_num(x[-1])[None, None].repeat(20, axis=1)


def test_blocked_sector_becomes_no_data_and_the_rest_is_the_hybrid_input(synthetic_root):
    x = EventReader(synthetic_root).load(E).x
    f = PpiInput(Spy(), synthetic_root)
    y = f.predict(x, event_id=E, seed=0)
    seen = f.inner.seen
    assert np.isnan(seen[:, :, :8]).all() and np.isfinite(x[:, 4:, :8]).all()  # synthetic PPI: left 8 columns
    assert np.isnan(seen[:, :4]).all()  # the hybrid input's no-coverage rows stay NaN
    assert np.array_equal(seen[:, 4:, 8:], x[:, 4:, 8:]) and seen.dtype == np.float32
    assert y.shape == (1, 20, 64, 64) and (f.name, f.n_members, f.cpu_parallel) == ("spy_ppinan", 1, True)


def test_pickled_copy_reads_the_index_itself(synthetic_root):
    """`nhabe eval` workers get the forecaster by pickle; the PPI index is read on first use, not shipped."""
    f = PpiInput(Spy(), synthetic_root)
    g = pickle.loads(pickle.dumps(f))
    assert g._ppi is None
    x = EventReader(synthetic_root).load(E).x
    assert np.array_equal(g.ppi_input(x, E), f.ppi_input(x, E), equal_nan=True)


def test_eval_config_input_key():
    from nhabe.__main__ import MODELS

    assert MODELS["lk"]({"buffer_mask": 0}).name == "lk_b0"
    assert MODELS["lk"]({"buffer_mask": 0, "input": "ppi"}).name == "lk_b0_ppinan"
    with pytest.raises(SystemExit):
        MODELS["lk"]({"input": "cmax"})
