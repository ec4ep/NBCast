"""CONSTRAINTS C11: constants fixed by the user's decisions. Changing one needs a new D-xx row first."""

from __future__ import annotations

import datetime as dt

from nhabe.data import splits
from nhabe.eval import protocol


def test_leads_thresholds_and_primary_endpoint_d15():
    assert protocol.N_LEADS == 20 and protocol.LEAD_MINUTES == 10
    assert protocol.THRESHOLDS == (1.0, 5.0, 10.0, 20.0, 30.0, 50.0)
    assert protocol.APPENDIX_THRESHOLDS == (50.0,)
    assert protocol.TABLE_LEADS == (1, 3, 6, 12, 18)
    assert protocol.PRIMARY_THRESHOLD == 10.0
    assert protocol.PRIMARY_LEADS == tuple(range(7, 19))  # +70 ... +180 min


def test_bootstrap_d29():
    assert protocol.BOOTSTRAP_BLOCK_DAYS == 5
    assert protocol.BOOTSTRAP_SENSITIVITY_BLOCKS == (3, 7)
    assert protocol.BOOTSTRAP_REPS == 10_000 and protocol.BOOTSTRAP_SEED == 0


def test_split_rule_d14_d28():
    assert splits.TEST_FIRST == dt.date(2023, 4, 1) and splits.TEST_LAST == dt.date(2023, 6, 30)
    assert splits.VAL_DAYS_OF_MONTH == (1, 2, 3) and splits.BUFFER_DAYS == 1
    assert splits.DEFAULT_SOURCE == "cases"
    assert splits.EXPECTED_COUNTS["cases"] == {
        "train": 30380, "val": 3373, "test": 4230, "dropped": 2908, "test_indep": 427, "val_indep": 353}
