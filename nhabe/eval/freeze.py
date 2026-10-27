"""Freezing for the single test scoring (TASKS F-01/F-02, D-31).

A model claimed in the thesis is frozen by turning its val eval config into test configs: split test (all
test_cases) and test_indep (ensemble metrics, RAPSD), `frozen = true`, and for a trained model the checkpoint
chosen on val pinned by path and sha256 (instead of "selected", which a later training run could change). A
frozen eval verifies the sha256 before it scores (`verify_checkpoint`); the harness also requires committed,
clean code and logs every test access. A model scored on *_indep only (STEPS, SPEC §7.1; STLDM, D-41) is frozen
from its val_indep config and gets the test_indep config alone.

    python -m nhabe freeze configs/eval/<model>_val.toml ...    -> configs/eval/test/<model>_test[_indep].toml
    python -m nhabe freeze configs/eval/<model>_val_indep.toml  -> configs/eval/test/<model>_test_indep.toml
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import tomlkit

TEST_SPLITS = ("test", "test_indep")


class FreezeError(RuntimeError):
    """A test config cannot be made, or a frozen model is not the one that was frozen."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _chosen_checkpoint(cfg: dict, repo: Path) -> str:
    """The checkpoint a trained model's val eval loaded: its `ckpt`, or the one in runs/<run>/selected.json."""
    if cfg.get("ckpt", "selected") != "selected":
        return str(cfg["ckpt"])
    run = tomlkit.parse((repo / cfg["train_config"]).read_text()).unwrap()["run"]
    chosen = json.loads((repo / "runs" / run / "selected.json").read_text())["chosen"]
    return f"runs/{run}/ckpt_{chosen}.pt"


def freeze_config(val_config: Path, out_dir: Path, *, repo: Path) -> list[Path]:
    """Write <name>_test.toml and <name>_test_indep.toml next to each other in out_dir; returns their paths."""
    cfg = tomlkit.parse(Path(val_config).read_text()).unwrap()
    if cfg.get("split") not in ("val", "val_indep") or cfg.get("limit"):
        raise FreezeError(f"{val_config}: freeze starts from a full val or val_indep config (no limit)")
    if cfg.get("frozen"):
        raise FreezeError(f"{val_config}: already frozen")
    indep_only = cfg["split"] == "val_indep"
    name = Path(val_config).stem.removesuffix("_val_indep" if indep_only else "_val")
    pinned = {}
    if "train_config" in cfg:
        ckpt = _chosen_checkpoint(cfg, repo)
        pinned = {"ckpt": ckpt, "ckpt_sha256": _sha256(repo / ckpt)}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for split in ("test_indep",) if indep_only else TEST_SPLITS:
        t = dict(cfg) | pinned | {"split": split, "frozen": True}
        t["out"] = str(Path(cfg["out"]).parent / split) if "out" in cfg else f"runs/eval/{name}/{split}"
        if "groups" in cfg:  # the life-cycle stages of the test cases are computed at freeze time (D-31)
            t["groups"] = str(Path(cfg["groups"]).parent / f"{split.removesuffix('_indep')}.json")
        path = out_dir / f"{name}_{split}.toml"
        path.write_text(f"# Frozen from {Path(val_config).name} for the single test scoring (D-31). Do not edit.\n"
                        + tomlkit.dumps(t))
        paths.append(path)
    return paths


def verify_checkpoint(cfg: dict, ckpt: Path | None) -> None:
    """Before a frozen eval: the loaded checkpoint has the sha256 recorded at freeze time."""
    if not cfg.get("frozen") or ckpt is None:
        return
    want = cfg.get("ckpt_sha256")
    if not want:
        raise FreezeError("a frozen trained model needs ckpt_sha256 (make the config with `nhabe freeze`)")
    got = _sha256(Path(ckpt))
    if got != want:
        raise FreezeError(f"{ckpt}: sha256 {got[:12]}… is not the frozen {want[:12]}…; the checkpoint changed")
