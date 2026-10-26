"""CONSTRAINTS C7 / D-31: the test split is scored once per frozen model, from committed code, and logged."""

from __future__ import annotations

import pytest

from nhabe.data.splits import TestSplitError
from nhabe.eval.harness import require_test_access

CLEAN = "a1b2c3d4e5f6 code:0011223344556677 2026-11-11T00:00:00Z"


@pytest.mark.parametrize("split", ["test", "test_indep", "test_events"])
def test_test_splits_need_frozen_config(split, tmp_path):
    with pytest.raises(TestSplitError):
        require_test_access("persistence", split, frozen=False, deployed=CLEAN, log=tmp_path / "log")


@pytest.mark.parametrize("deployed", ["no-commit code:00 2026", "a1b2c3d4e5f6-dirty code:00 2026", ""])
def test_test_split_needs_committed_code(deployed, tmp_path):
    with pytest.raises(TestSplitError, match="commit"):
        require_test_access("persistence", "test", frozen=True, deployed=deployed, log=tmp_path / "log")


def test_frozen_test_access_is_logged(tmp_path):
    log = tmp_path / "test_access.log"
    require_test_access("persistence", "test", frozen=True, deployed=CLEAN, log=log)
    require_test_access("lk", "test_indep", frozen=True, deployed=CLEAN, log=log)
    lines = log.read_text().splitlines()
    assert len(lines) == 2 and "persistence" in lines[0] and "test_indep" in lines[1] and CLEAN in lines[1]


@pytest.mark.parametrize("split", ["val", "val_indep", "val_events"])
def test_val_splits_need_nothing(split, tmp_path):
    log = tmp_path / "log"
    require_test_access("persistence", split, frozen=False, deployed="", log=log)
    assert not log.exists()
