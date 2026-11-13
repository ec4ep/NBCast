"""Command line of the thesis code.

    python -m nhabe eval configs/eval/<name>.toml
    python -m nhabe train configs/train/<run>.toml
    python -m nhabe report configs/report/<name>.toml          -> runs/reports/<name>/<name>.{md,json}
    python -m nhabe check-results configs/report/<name>.toml   (regenerates, diffs docs/results/<name>.*)
    python -m nhabe freeze configs/eval/<model>_val.toml ...    -> configs/eval/test/ (D-31, F-01)

An eval config holds: model, split (val, val_indep, val_events, test, test_indep, test_events), and
optionally root, manifest, subset ("velocity": C and C-base), clutter_dir ("" = none), region_side, limit,
out, frozen; trained models add their own keys (model_b, nowcastnet_ft: train_config, ckpt, name; stldm and
nowcastnet_ft also n_members; stldm also sampling_steps; model_b_ens: train_configs, ckpts, name; mix: members, name).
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
from nhabe.eval.freeze import freeze_config, verify_checkpoint, verify_checkpoints
from nhabe.eval.harness import evaluate
from nhabe.eval.provenance import NOT_MODEL, model_identity
from nhabe.eval.report import check_results, write_report
from nhabe.forecasters.mix import ModelMix
from nhabe.forecasters.nowcastnet import NowcastNetZS
from nhabe.forecasters.persistence import Persistence
from nhabe.forecasters.pysteps_models import PystepsLK, PystepsSPROG, PystepsSTEPS
from nhabe.models.earthformer import eval_forecaster as earthformer_forecaster
from nhabe.models.model_a import eval_forecaster as model_a_forecaster
from nhabe.models.model_b import ensemble_forecaster as model_b_ens_forecaster
from nhabe.models.model_b import eval_forecaster as model_b_forecaster
from nhabe.models.nowcastnet_ft import eval_forecaster as nowcastnet_ft_forecaster
from nhabe.models.stldm import eval_forecaster as stldm_forecaster
from nhabe.paths import DATA_ROOT, REPO, assert_writable
from nhabe.train.api import TrainConfig

DEFAULT_ROOT = DATA_ROOT
VELOCITY_SUBSET = REPO / "meta/splits/NHB_CD1_hyb.velocity.json"
MANIFESTS = {"cases": REPO / "meta/splits/NHB_CD1_hyb.json", "events": REPO / "meta/splits/NHB_CD1_hyb.events.json"}
MODELS = {
    "persistence": lambda cfg: Persistence(),
    "nowcastnet_zs": lambda cfg: NowcastNetZS(pool=int(cfg.get("pool", 1)), n_members=int(cfg.get("n_members", 8)),
                                              device=cfg.get("device", "cuda:0")),
    "lk": lambda cfg: _input_variant(cfg, PystepsLK(buffer_mask=int(cfg.get("buffer_mask", 10)))),
    "sprog": lambda cfg: PystepsSPROG(n_cascade_levels=int(cfg.get("n_cascade_levels", 6)),
                                      ar_order=int(cfg.get("ar_order", 2)),
                                      buffer_mask=int(cfg.get("buffer_mask", 10))),
    "steps": lambda cfg: PystepsSTEPS(n_members=int(cfg.get("n_members", 8)),
                                      n_cascade_levels=int(cfg.get("n_cascade_levels", 6)),
                                      ar_order=int(cfg.get("ar_order", 2)),
                                      buffer_mask=int(cfg.get("buffer_mask", 10))),
    "model_a": model_a_forecaster,
    "model_b": model_b_forecaster,
    "model_b_ens": model_b_ens_forecaster,
    "stldm": stldm_forecaster,
    "earthformer": earthformer_forecaster,  # D-71 baseline
    "nowcastnet_ft": nowcastnet_ft_forecaster,
    "mix": lambda cfg: _mix_forecaster(cfg),
}


def _input_variant(cfg: dict, forecaster):
    """`input = "ppi"`: the 0.5° PPI frames as input, blocked sector = no data (M0-13 sensitivity check); the key
    is part of model_id, so the run never pairs with the hybrid-input run as the same model."""
    if cfg.get("input", "hyb") == "hyb":
        return forecaster
    if cfg["input"] != "ppi":
        raise SystemExit(f"unknown input {cfg['input']!r} (hyb | ppi)")
    from nhabe.forecasters.input_variants import PpiInput

    return PpiInput(forecaster, Path(cfg.get("root", DEFAULT_ROOT)).expanduser())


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


TRAIN_TOML_EXTRAS = {"root", "val_limit", "device"}  # train TOML keys that are not TrainConfig fields




def _mix_forecaster(cfg: dict) -> ModelMix:
    """D-60: a mixture of models scored as one ensemble. Eval TOML keys: members (the members' own eval TOMLs,
    whose split / out / groups ... are ignored), name, device (passed to every member)."""
    models = []
    for path in cfg["members"]:
        p = Path(path)
        mcfg = tomlkit.parse((p if p.is_absolute() else REPO / p).read_text()).unwrap()
        mcfg = {k: v for k, v in mcfg.items() if k not in NOT_MODEL}
        mcfg |= {k: cfg[k] for k in ("device", "root") if k in cfg}
        models.append(MODELS[mcfg["model"]](mcfg))
    return ModelMix(models, cfg.get("name", "+".join(m.name for m in models)))


def _model_id(cfg: dict, forecaster) -> str:
    """Which model scored: its eval settings plus, for a trained model, the sha256 of the checkpoint it loaded.
    Test P_QM fits its map on the val run of the same model_id only (D-30)."""
    ckpt = getattr(forecaster, "checkpoint", None)
    ckpts = getattr(forecaster, "checkpoints", None)  # a seed ensemble (D-58): every member's checkpoint
    return model_identity(cfg, _sha256(Path(ckpt)) if ckpt is not None else None,
                          [_sha256(Path(c)) for c in ckpts] if ckpts else None)


def cmd_eval(config: Path) -> dict:
    cfg = tomlkit.parse(Path(config).read_text()).unwrap()
    model, split = cfg["model"], cfg["split"]
    root = Path(cfg.get("root", DEFAULT_ROOT)).expanduser()
    case_ids, manifest = cases_for(split, Path(cfg["manifest"]) if cfg.get("manifest") else None, root,
                                   cfg.get("subset"))
    limit = int(cfg["limit"]) if cfg.get("limit") else None
    if limit:
        case_ids = case_ids[:limit]
    clutter_dir = cfg.get("clutter_dir", str(REPO / "meta" / "clutter"))
    clutter = load_clutter(Path(clutter_dir)) if clutter_dir else None
    reader = EventReader(root, clutter=clutter, mask_cfg=MaskConfig(region_side=int(cfg.get("region_side", 384))))
    out = Path(cfg.get("out", Path("runs") / "eval" / model / split))
    out = out if out.is_absolute() else REPO / out
    if limit:  # a smoke never lands where the full run lives (test P_QM fits its map on <model>/val, D-30)
        out = out.with_name(f"{out.name}_limit{limit}")
    forecaster = MODELS[model](cfg)
    verify_checkpoint(cfg, getattr(forecaster, "checkpoint", None))  # a frozen model is the one that was frozen
    verify_checkpoints(cfg, getattr(forecaster, "checkpoints", None))  # ... and every member of a frozen ensemble
    provenance = {"split_manifest": _sha256(manifest),
                  "clutter": _sha256(Path(clutter_dir) / "clutter.png") if clutter_dir else "none",
                  "limit": limit, "subset": cfg.get("subset"), "model_id": _model_id(cfg, forecaster)}
    groups = None
    if cfg.get("groups"):  # case -> group, e.g. runs/lifecycle/<split>.json from nhabe.eval.lifecycle (D-39)
        g = Path(cfg["groups"])
        groups = json.loads((g if g.is_absolute() else REPO / g).read_text())["stages"]
    metrics = evaluate(forecaster, reader, case_ids, split, out, provenance=provenance,
                       deployed=deployed_stamp(), frozen=bool(cfg.get("frozen", False)), groups=groups,
                       workers=int(cfg.get("workers", 1)))  # speed only: identical numbers, not in model_id
    print(f"{model} on {split}: {len(case_ids)} cases, P = {metrics['P']:.4f} -> {out}")
    return metrics


def build_model(cfg: TrainConfig):
    """The model of a train config, its initial weights fixed by cfg.seed (seeded before construction: the loop's
    own seeding comes too late for the initialisation)."""
    import torch

    from nhabe.train.registry import TRAIN_MODELS

    if bool(cfg.model_args.get("velocity", False)) != cfg.velocity:  # one without the other fails hours later
        raise ValueError(f"{cfg.run}: velocity = {cfg.velocity} but model_args.velocity = "
                         f"{cfg.model_args.get('velocity', False)}; direction C sets both (D-52)")
    torch.manual_seed(cfg.seed)
    return TRAIN_MODELS[cfg.model](cfg)


def cmd_train(config: Path) -> dict:
    from nhabe.train.loop import train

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
    model = build_model(cfg)
    model.velocity_reader = vel_reader  # validation forecasts of a velocity model read the case's channels
    if getattr(model, "cmax_film", False):  # B4-cmax (D-62): training crops and validation forecasts
        from nhabe.data.cmax import CmaxReader

        model.cmax_reader = CmaxReader(root)
    if getattr(model, "sat_film", False):  # satellite row (D-66): training crops and validation forecasts
        from nhabe.data.himawari import SatReader

        model.sat_reader = SatReader(REPO / model.sat_root, shuffle=model.sat_shuffle)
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


def cmd_export_thesis(report_json: Path) -> None:
    """F-02: CSV + PNG for the thesis from a report JSON, next to it (fetch with scripts/fetch_results.sh)."""
    from nhabe.eval.thesis import export

    out = assert_writable(Path(report_json).resolve().parent / "thesis")
    for f in export(report_json, out):
        print(f"wrote {f}")


def cmd_freeze(configs: list[Path]) -> None:
    """F-01: test configs from val configs, checkpoints pinned (D-31); review them, then commit before scoring."""
    for c in configs:
        for path in freeze_config(c, REPO / "configs" / "eval" / "test", repo=REPO):
            print(f"wrote {path.relative_to(REPO)}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m nhabe", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("eval", help="score one model on one split").add_argument("config", type=Path)
    sub.add_parser("train", help="train one model with the shared loop").add_argument("config", type=Path)
    sub.add_parser("report", help="milestone report from run directories").add_argument("config", type=Path)
    sub.add_parser("check-results", help="regenerate a report and diff docs/results").add_argument("config",
                                                                                                   type=Path)
    sub.add_parser("freeze", help="test configs from val configs, checkpoints pinned (D-31)").add_argument(
        "config", type=Path, nargs="+")
    sub.add_parser("export-thesis", help="thesis CSV + PNG from a report JSON (F-02)").add_argument(
        "config", type=Path)
    args = p.parse_args(argv)
    {"eval": cmd_eval, "train": cmd_train, "report": cmd_report, "check-results": cmd_check_results,
     "freeze": cmd_freeze, "export-thesis": cmd_export_thesis}[args.cmd](args.config)


if __name__ == "__main__":
    main()
