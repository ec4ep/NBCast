"""CONSTRAINTS C7: the test split is refused for training and model selection."""

import pytest

from nhabe.data import EventReader, TestSplitError, TrainCrops, eval_events, require_not_test


def test_require_not_test():
    require_not_test("train", "training")
    require_not_test("val", "model selection")
    with pytest.raises(TestSplitError):
        require_not_test("test", "training")
    with pytest.raises(ValueError):
        require_not_test("test_indep", "training")


def test_train_crops_refuse_test(synthetic_root):
    reader = EventReader(synthetic_root)
    with pytest.raises(TestSplitError):
        TrainCrops(reader, ["202108011200"], "test")


def test_selection_refuses_test_but_report_allows(synthetic_root):
    reader = EventReader(synthetic_root)
    with pytest.raises(TestSplitError):
        next(eval_events(reader, ["202108011200"], "test", "select"))
    assert next(eval_events(reader, ["202108011200"], "test", "report")).event_id == "202108011200"
    with pytest.raises(ValueError):
        next(eval_events(reader, ["202108011200"], "val", "tune"))
