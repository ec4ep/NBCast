"""Command line of the thesis code.

    python -m nhabe eval configs/eval/<name>.toml
    python -m nhabe train configs/train/<run>.toml
    python -m nhabe report configs/report/<name>.toml          -> runs/reports/<name>/<name>.{md,json}
    python -m nhabe check-results configs/report/<name>.toml   (regenerates, diffs docs/results/<name>.*)

An eval config holds: model, split (val, val_indep, val_events, test, test_indep, test_events), and
optionally root, manifest, subset ("velocity": C and C-base), clutter_dir ("" = none), region_side, limit,
out, frozen; trained models add their own keys (model_b: train_config, ckpt, name).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import subprocess
from pathlib import Path

import tomlkit

from nhabe.data.masks import MaskConfig, load_clutter
from nhabe.data.reader import EventReader
from nhabe.data.sampler import load_weights, restrict, select_days
from nhabe.data.splits import load_split
from nhabe.eval.harness import evaluate
from nhabe.eval.report import check_results, write_report
from nhabe.forecasters.nowcastnet import NowcastNetZS
from nhabe.forecasters.persistence import Persistence
from nhabe.forecasters.pysteps_models import PystepsLK, PystepsSPROG, PystepsSTEPS
from nhabe.models.model_a import eval_forecaster as model_a_forecaster
from nhabe.models.model_b import eval_forecaster as model_b_forecaster
from nhabe.paths import DATA_ROOT, REPO, assert_writable
from nhabe.train.api import TrainConfig

DEFAULT_ROOT = DATA_ROOT
VELOCITY_SUBSET = REPO / "meta/splits/NHB_CD1_hyb.velocity.json"
MANIFESTS = {"cases": REPO / "meta/splits/NHB_CD1_hyb.json", "events": REPO / "meta/splits/NHB_CD1_hyb.events.json"}
MODELS = {
    "persistence": lambda cfg: Persistence(),
    "nowcastnet_zs": lambda cfg: NowcastNetZS(pool=int(cfg.get("pool", 1)), n_members=int(cfg.get("n_members", 8)),
                                              device=cfg.get("device", "cuda:0")),
    "lk": lambda cfg: PystepsLK(buffer_mask=int(cfg.get("buffer_mask", 10))),
    "sprog": lambda cfg: PystepsSPROG(n_cascade_levels=int(cfg.get("n_cascade_levels", 6)),
                                      ar_order=int(cfg.get("ar_order", 2)),
                                      buffer_mask=int(cfg.get("buffer_mask", 10))),
    "steps": lambda cfg: PystepsSTEPS(n_members=int(cfg.get("n_members", 8)),
                                      n_cascade_levels=int(cfg.get("n_cascade_levels", 6)),
                                      ar_order=int(cfg.get("ar_order", 2)),
                                      buffer_mask=int(cfg.get("buffer_mask", 10))),
    "model_a": model_a_forecaster,
    "model_b": model_b_forecaster,
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def deployed_stamp() -> str:
    """DEPLOYED on the GPU host (written by scripts/sync_gpu.sh); git describe when run from the repo."""
    stamp = REPO / "DEPLOYED"
    if stamp.exists():
        return stamp.read_text().strip()
    r = subprocess.run(["git", "-C", str(REPO), "describe", "--always", "--dirty"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else "no-commit"


def cases_for(split: str, manifest: Path | None, root: Path, subset: str | None = None) -> tuple[list[str], Path]:
    """`test_events` / `val_events` read the secondary events manifest; everything else the cases manifest.
    subset = "velocity": the cases of the split that have velocity (C and C-base, SPEC §7.6), from the velocity
    manifest, which must have been built from the current cases manifest."""
    if subset == "velocity":
        v = json.loads(VELOCITY_SUBSET.read_text())
        load_split(MANIFESTS["cases"], split, root=root)  # C3 hash checks of the catalogue
        if v["sha256"]["manifest"] != _sha256(MANIFESTS["cases"]):
            raise SystemExit(f"{VELOCITY_SUBSET} was built from another cases manifest; rebuild it")
        return list(v[split]), VELOCITY_SUBSET
    if subset is not None:
        raise SystemExit(f"unknown subset {subset!r}")
    if split.endswith("_events"):
        path, name = manifest or MANIFESTS["events"], split.removesuffix("_events")
    else:
        path, name = manifest or MANIFESTS["cases"], split
    return load_split(path, name, root=root), path


TRAIN_TOML_EXTRAS = {"root", "val_limit"}  # train TOML keys that are not TrainConfig fields


def cmd_eval(config: Path) -> dict:
    cfg = tomlkit.parse(Path(config).read_text()).unwrap()
    model, split = cfg["model"], cfg["split"]
    root = Path(cfg.get("root", DEFAULT_ROOT)).expanduser()
    case_ids, manifest = cases_for(split, Path(cfg["manifest"]) if cfg.get("manifest") else None, root,
                                   cfg.get("subset"))
    if cfg.get("limit"):
        case_ids = case_ids[: int(cfg["limit"])]
    clutter_dir = cfg.get("clutter_dir", str(REPO / "meta" / "clutter"))
    clutter = load_clutter(Path(clutter_dir)) if clutter_dir else None
    reader = EventReader(root, clutter=clutter, mask_cfg=MaskConfig(region_side=int(cfg.get("region_side", 384))))
    provenance = {"split_manifest": _sha256(manifest),
                  "clutter": _sha256(Path(clutter_dir) / "clutter.png") if clutter_dir else "none"}
    out = Path(cfg.get("out", Path("runs") / "eval" / model / split))
    out = out if out.is_absolute() else REPO / out
    metrics = evaluate(MODELS[model](cfg), reader, case_ids, split, out, provenance=provenance,
                       deployed=deployed_stamp(), frozen=bool(cfg.get("frozen", False)))
    print(f"{model} on {split}: {len(case_ids)} cases, P = {metrics['P']:.4f} -> {out}")
    return metrics


def cmd_train(config: Path) -> dict:
    from nhabe.train.loop import train
    from nhabe.train.registry import TRAIN_MODELS

    raw = tomlkit.parse(Path(config).read_text()).unwrap()
    fields = {f.name for f in dataclasses.fields(TrainConfig)}
    unknown = set(raw) - fields - TRAIN_TOML_EXTRAS
    if unknown:  # a misspelt key would otherwise fall back to its default without a word
        raise SystemExit(f"{config}: unknown keys {sorted(unknown)}")
    cfg = TrainConfig(**{k: v for k, v in raw.items() if k in fields})
    root = Path(raw.get("root", DEFAULT_ROOT)).expanduser()
    clutter_dir = REPO / "meta" / "clutter"
    reader = EventReader(root, clutter=load_clutter(clutter_dir), mask_cfg=MaskConfig())
    ids, q, sampler_cfg = load_weights(REPO / "meta" / "sampler")
    if cfg.days_fraction < 1:  # axis D (D-27): nested subset of train days, seed 0
        ids, q = restrict(ids, q, select_days(ids, cfg.days_fraction, seed=0))
    val_indep, manifest = cases_for("val_indep", None, root)
    val_all, _ = cases_for("val", None, root)
    vel_reader, vel_meta = None, {}
    if cfg.velocity or cfg.velocity_subset:  # C and C-base: the cases with velocity only (SPEC §7.6)
        from nhabe.data.velocity import VelocityReader, velocity_windows

        ids, q = velocity_windows(ids, q, VELOCITY_SUBSET, "train")
        subset = json.loads(VELOCITY_SUBSET.read_text())
        val_indep, val_all = subset["val_indep"], subset["val"]
        vel_meta = {"velocity_subset": _sha256(VELOCITY_SUBSET)}
        if cfg.velocity:
            vel_reader = VelocityReader(root)
    if raw.get("val_limit"):  # smoke runs only: never for a run whose numbers are reported
        val_indep, val_all = val_indep[: raw["val_limit"]], val_all[: raw["val_limit"]]
    model = TRAIN_MODELS[cfg.model](cfg)
    model.velocity_reader = vel_reader  # validation forecasts of a velocity model read the case's channels
    meta = vel_meta | {"deployed": deployed_stamp(), "split_manifest": _sha256(manifest),
            "clutter": _sha256(clutter_dir / "clutter.png"),
            "sampler_weights": _sha256(REPO / "meta" / "sampler" / "weights.npz"), "n_train_windows": len(ids),
            "n_params": sum(p.numel() for p in model.parameters())}
    selected = train(cfg, model, reader, ids, q, val_indep, val_all, REPO / "runs" / cfg.run, meta=meta,
                     device=raw.get("device", "cuda:0"), sampler_cfg=sampler_cfg, vel_reader=vel_reader)
    print(f"{cfg.run}: {selected}")
    return selected


def _report_spec(config: Path) -> dict:
    return tomlkit.parse(Path(config).read_text()).unwrap()


def cmd_report(config: Path) -> None:
    spec = _report_spec(config)
    md, js = write_report(spec, assert_writable(REPO / "runs" / "reports" / spec["name"]), root=REPO)
    print(f"wrote {md} and {js}; copy them to docs/results with scripts/fetch_results.sh {spec['name']}")


def cmd_check_results(config: Path) -> None:
    """C4: the committed docs/results/<name>.md and .json must equal a regeneration from the run directories."""
    spec = _report_spec(config)
    out = REPO / "docs" / "results"
    problems = check_results(spec, out / f"{spec['name']}.md", out / f"{spec['name']}.json", root=REPO)
    for p in problems:
        print(p)
    if problems:
        raise SystemExit(f"check-results: {spec['name']} differs from its run directories")
    print(f"check-results: {spec['name']} ok")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m nhabe", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("eval", help="score one model on one split").add_argument("config", type=Path)
    sub.add_parser("train", help="train one model with the shared loop").add_argument("config", type=Path)
    sub.add_parser("report", help="milestone report from run directories").add_argument("config", type=Path)
    sub.add_parser("check-results", help="regenerate a report and diff docs/results").add_argument("config",
                                                                                                   type=Path)
    args = p.parse_args(argv)
    {"eval": cmd_eval, "train": cmd_train, "report": cmd_report,
     "check-results": cmd_check_results}[args.cmd](args.config)


if __name__ == "__main__":
    main()
