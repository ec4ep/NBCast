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


# eval TOML keys that say where and how to score, not which model: left out of the model's identity
# (`nhabe eval` records model_identity(...) as the run's model_id)
NOT_MODEL = frozenset({"split", "out", "limit", "frozen", "manifest", "subset", "groups", "root", "name", "device",
                       "clutter_dir", "region_side", "workers"})


def model_identity(cfg: Mapping[str, object], checkpoint_sha256: str | None = None,
                   checkpoints_sha256: list[str] | None = None) -> str:
    """model_id of an eval: its settings minus NOT_MODEL, plus the sha256 of the checkpoint(s) actually loaded."""
    ident = {k: v for k, v in cfg.items() if k not in NOT_MODEL}
    if checkpoint_sha256 is not None:
        ident["checkpoint_sha256"] = checkpoint_sha256
    if checkpoints_sha256:
        ident["checkpoints_sha256"] = list(checkpoints_sha256)
    return hashlib.sha256(json.dumps(ident, sort_keys=True, default=str).encode()).hexdigest()


def frozen_matches_val(test_cfg: Mapping[str, object], val_cfg: Mapping[str, object], test_model_id: str,
                       val_model_id: str | None) -> bool:
    """A frozen test config pins the checkpoint(s) by path and sha256, so its model_id differs from its val run's
    (ckpt = "selected" there). It is the same model when both recorded ids are reproduced from the two configs with
    the pinned sha256s: then the val run loaded exactly the frozen weights (D-30: test P_QM / P_opt need that run)."""
    if not test_cfg.get("frozen"):
        return False
    if val_model_id is None:  # a val run scored before model_id was recorded: only an untrained model (no weights)
        if any(k in test_cfg for k in ("ckpt_sha256", "ckpt_sha256s", "train_config", "train_configs")):
            return False  # trained weights cannot be checked without the val run's model_id
        return model_identity(test_cfg) == test_model_id == model_identity(val_cfg)
    if "ckpt_sha256" in test_cfg:
        kw = {"checkpoint_sha256": str(test_cfg["ckpt_sha256"])}
    elif "ckpt_sha256s" in test_cfg:
        kw = {"checkpoints_sha256": [str(s) for s in test_cfg["ckpt_sha256s"]]}  # type: ignore[union-attr]
    else:
        return False
    return model_identity(test_cfg, **kw) == test_model_id and model_identity(val_cfg, **kw) == val_model_id
