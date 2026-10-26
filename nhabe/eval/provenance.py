"""What a run scored, as hashes (CONSTRAINTS C13): runs are paired in the bootstrap only when these match."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping

from nhabe.data.masks import MaskConfig

from .protocol import N_LEADS, PRIMARY_LEADS, PRIMARY_THRESHOLD, THRESHOLDS

PAIR_KEYS = ("split_manifest", "clutter", "eval_config", "cases")


class ProvenanceError(RuntimeError):
    """Two runs scored different data, masks or rules; comparing them would be meaningless."""


def sha256_json(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def cases_hash(case_ids: Iterable[str]) -> str:
    return sha256_json(sorted(case_ids))


def eval_config_hash(mask_cfg: MaskConfig) -> str:
    return sha256_json({
        "thresholds": THRESHOLDS, "n_leads": N_LEADS, "primary_threshold": PRIMARY_THRESHOLD,
        "primary_leads": PRIMARY_LEADS, "region_side": mask_cfg.region_side,
        "exclude_filled": mask_cfg.exclude_filled, "use_clutter": mask_cfg.use_clutter,
    })


def assert_pairable(a: Mapping[str, object], b: Mapping[str, object]) -> None:
    for key in PAIR_KEYS:
        va, vb = a.get(key), b.get(key)
        if va is None or vb is None:
            raise ProvenanceError(f"{key}: missing from a run's provenance")
        if va != vb:
            raise ProvenanceError(f"{key}: {va} != {vb}")
