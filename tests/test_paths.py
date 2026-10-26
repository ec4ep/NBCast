"""CONSTRAINTS C6: code may only write under runs/, predictions/ and meta/ of this checkout."""

from __future__ import annotations

from pathlib import Path

import pytest

from nhabe.paths import REPO, assert_writable


@pytest.mark.parametrize("rel", ["runs/eval/x/metrics.json", "predictions/b/202306011200.npz", "meta/sampler/w.json"])
def test_allowed_roots(rel):
    assert assert_writable(REPO / rel) == (REPO / rel).resolve()


@pytest.mark.parametrize("path", [
    Path.home() / "nowcastnet-rewritten/data/weights/nowcastnet.pt",
    Path.home() / "nowcastnet-rewritten/data/nhabe/frames/x.png",
    Path.home() / "Desktop/nhabe/a.rar",
    Path.home() / "Documents/ecaep/datn/main.typ",
    REPO / "runs/../nhabe/eval/harness.py",
    REPO / "runsX/escape.json",
    Path("/tmp/x.json"),
])
def test_refused(path):
    with pytest.raises(PermissionError):
        assert_writable(path)


def test_explicit_roots_for_tests(tmp_path):
    assert assert_writable(tmp_path / "a" / "b.json", roots=[tmp_path]) == tmp_path / "a" / "b.json"
    with pytest.raises(PermissionError):
        assert_writable(tmp_path.parent / "elsewhere.json", roots=[tmp_path])
