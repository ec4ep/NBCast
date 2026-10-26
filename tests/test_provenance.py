"""CONSTRAINTS C13: two runs are compared (paired bootstrap) only when they scored the same thing."""

from __future__ import annotations

import pytest

from nhabe.eval.provenance import PAIR_KEYS, ProvenanceError, assert_pairable, cases_hash

BASE = {"split_manifest": "a" * 64, "clutter": "b" * 64, "eval_config": "c" * 64, "cases": "d" * 64}


def test_identical_runs_pair():
    assert_pairable(dict(BASE), dict(BASE))


@pytest.mark.parametrize("key", PAIR_KEYS)
def test_any_hash_mismatch_refused(key):
    other = dict(BASE) | {key: "e" * 64}
    with pytest.raises(ProvenanceError, match=key):
        assert_pairable(BASE, other)


@pytest.mark.parametrize("key", PAIR_KEYS)
def test_missing_key_is_not_a_match(key):
    a = {k: v for k, v in BASE.items() if k != key}
    with pytest.raises(ProvenanceError, match=key):
        assert_pairable(a, dict(a))  # both missing: None == None must not count as equal


def test_cases_hash_ignores_order_but_not_content():
    assert cases_hash(["202108011200", "202108021200"]) == cases_hash(["202108021200", "202108011200"])
    assert cases_hash(["202108011200"]) != cases_hash(["202108011230"])
