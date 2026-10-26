"""Commands that write the committed data artefacts under meta/ (run on the GPU host, copy back; local is canonical).

    python -m nhabe.data split   <data_root> [--source cases|events] [--force]
    python -m nhabe.data clutter-stats <data_root>
    python -m nhabe.data clutter <data_root> [--max-dbz-std auto|none|X]
    python -m nhabe.data sampler <data_root> [--split train]
    python -m nhabe.data monthly <data_root>
    python -m nhabe.data velocity-subset <data_root>

All of them read the data root only (D-17).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .catalog import STREAM, read_index
from .masks import ClutterConfig, clutter_rule, load_clutter, save_clutter
from .reader import EventReader
from .sampler import SamplerConfig, compute_weights, save_weights
from .splits import DEFAULT_SOURCE, EXPECTED_COUNTS, SOURCES, load_split, manifest_path, write_manifest

REPO = Path(__file__).resolve().parents[2]
CLUTTER = REPO / "meta" / "clutter"


def cmd_split(args) -> None:
    out = args.out or manifest_path(REPO, args.stream)
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists; the split is frozen (D-14). Pass --force only after a new D-xx.")
    m = write_manifest(args.root, out, args.stream, args.source)
    print(json.dumps(m["counts"]))
    want = EXPECTED_COUNTS[args.source] if args.stream == STREAM else {}
    bad = {k: (m["counts"][k], v) for k, v in want.items() if m["counts"][k] != v}
    if bad:
        raise SystemExit(f"counts differ from the agreed numbers (got, expected): {bad}")
    print(f"wrote {out}")


def cmd_clutter_stats(args) -> None:
    from . import clutter

    index = read_index(args.root, args.stream)
    slots = clutter.train_slots(index)
    cfg = ClutterConfig()
    st = clutter.echo_stats(args.root, slots, index, cfg.echo_dbz, args.workers)
    clutter.save_stats(CLUTTER / "stats.npz", st, {"n_frames": len(slots)})
    freq = st.freq
    print(f"{len(slots)} train frames; echo >= {cfg.echo_dbz:g} dBZ frequency: median {np.median(freq):.4f}, "
          f"p99 {np.quantile(freq, 0.99):.4f}, max {freq.max():.4f}")


def cmd_clutter(args) -> None:
    import hashlib

    from . import clutter

    st = clutter.load_stats(CLUTTER / "stats.npz")
    if args.max_dbz_std == "auto":
        max_std, rule = clutter.auto_max_dbz_std(st, ClutterConfig()), "median dBZ std of non-candidate pixels"
    elif args.max_dbz_std == "none":
        max_std, rule = None, "not applied"
    else:
        max_std, rule = float(args.max_dbz_std), "given on the command line"
    cfg = ClutterConfig(max_dbz_std=max_std)
    mask = clutter_rule(st, cfg)
    index = read_index(args.root, args.stream)
    diag, hits = clutter.diagnose(args.root, index, mask)
    stats_sha = hashlib.sha256((CLUTTER / "stats.npz").read_bytes()).hexdigest()
    n_candidates = int(clutter_rule(st, ClutterConfig()).sum())
    save_clutter(CLUTTER, mask, cfg, {"frames": "train days of the D-14/D-28 manifest", "stats_sha256": stats_sha,
                                      "max_dbz_std_rule": rule, "n_candidates": n_candidates,
                                      "diagnostic_dry_val": diag})
    clutter.figure(CLUTTER / "clutter_report.png", st, mask, cfg, hits)
    print(json.dumps({"n_pixels": int(mask.sum())} | diag))


def cmd_sampler(args) -> None:
    manifest = manifest_path(REPO, args.stream)
    ids = load_split(manifest, args.split, root=args.root)
    cfg = SamplerConfig()
    reader = EventReader(args.root, clutter=load_clutter(CLUTTER), stream=args.stream)
    q = compute_weights(reader, ids, args.split, cfg, workers=args.workers)
    m = json.loads(manifest.read_text())
    clutter_meta = json.loads((CLUTTER / "clutter.json").read_text())
    out = save_weights(REPO / "meta" / "sampler", ids, q, cfg,
                       {"split": args.split, "source": m["source"], "catalogue_sha256": m["sha256"],
                        "clutter_png_sha256": clutter_meta["clutter_png_sha256"]})
    print(f"{len(ids)} windows x {q.shape[1] ** 2} crops, q mean {q.mean():.4g}, max {q.max():.4g} -> {out}")


def cmd_monthly(args) -> None:
    from .monthly import RAINY_COV20, flag_outliers, monthly_stats, same_month_ratio

    stats = monthly_stats(read_index(args.root, args.stream))
    for m, r in same_month_ratio(stats).items():
        stats[m]["cov35_ratio_vs_same_month"] = r
    flags = {"rule": "cov35/cov20 < 0.5 x median of the same calendar month in other years",
             "months": flag_outliers(stats)}
    out = REPO / "meta" / "monthly" / f"{args.stream}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"stream": args.stream, "rainy_cov20": RAINY_COV20, "flags": flags,
                               "note": "report only; 2023-04..06 are test months, statistics only",
                               "months": stats}, indent=1) + "\n")
    print(f"{len(stats)} months, flagged: {flags} -> {out}")


def cmd_velocity_subset(args) -> None:
    from .velocity import velocity_subset

    manifest = manifest_path(REPO, args.stream)
    sub = velocity_subset(manifest, args.root)
    out = manifest.with_name(f"{args.stream}.velocity.json")
    out.write_text(json.dumps(sub, indent=1) + "\n")
    print(f"{json.dumps(sub['counts'])} -> {out}")


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m nhabe.data", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split", help="write the split manifest meta/splits/<stream>.json")
    s.add_argument("root", type=Path, help="radar_prep output root (read only)")
    s.add_argument("--stream", default=STREAM)
    s.add_argument("--source", choices=SOURCES, default=DEFAULT_SOURCE)
    s.add_argument("--out", type=Path, default=None)
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_split)
    c = sub.add_parser("clutter-stats", help="echo statistics over every train frame -> meta/clutter/stats.npz")
    c.add_argument("root", type=Path)
    c.add_argument("--stream", default=STREAM)
    c.add_argument("--workers", type=int, default=16)
    c.set_defaults(func=cmd_clutter_stats)
    c = sub.add_parser("clutter", help="clutter mask + report figure + dry-val persistence diagnostic")
    c.add_argument("root", type=Path)
    c.add_argument("--stream", default=STREAM)
    c.add_argument("--max-dbz-std", default="auto", help="auto | none | a number")
    c.set_defaults(func=cmd_clutter)
    w = sub.add_parser("sampler", help="precompute importance-sampling weights into meta/sampler/")
    w.add_argument("root", type=Path)
    w.add_argument("--stream", default=STREAM)
    w.add_argument("--split", default="train")
    w.add_argument("--workers", type=int, default=16)
    w.set_defaults(func=cmd_sampler)
    mo = sub.add_parser("monthly", help="monthly reflectivity report -> meta/monthly/<stream>.json")
    mo.add_argument("root", type=Path)
    mo.add_argument("--stream", default=STREAM)
    mo.set_defaults(func=cmd_monthly)
    v = sub.add_parser("velocity-subset", help="cases with CD2 velocity -> meta/splits/<stream>.velocity.json")
    v.add_argument("root", type=Path)
    v.add_argument("--stream", default=STREAM)
    v.set_defaults(func=cmd_velocity_subset)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
