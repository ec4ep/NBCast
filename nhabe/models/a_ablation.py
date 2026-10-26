"""M3-05: inference ablation of A over the number of Euler steps K and of members M on val_indep (SPEC §7.5).

    python -m nhabe.models.a_ablation configs/eval/a_val_indep.toml     # writes the 12 grid configs
    for c in configs/eval/a_abl/*.toml; do $PY -m nhabe eval $c; done    # scored by the one harness (C4)

Members share their noise across K and M (flow_head.sample), so M = 4 is the first 4 members of M = 8 and every
cell differs from its neighbour only by the varied setting. Selection is on val_indep only (D-31).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import tomlkit

KS = (1, 4, 8, 16)
MS = (4, 8, 16)


def grid_configs(base: dict, out_dir: Path, ks=KS, ms=MS) -> list[Path]:
    if base.get("model") != "model_a":
        raise ValueError("the base config must score model_a")
    if not str(base.get("split", "")).startswith("val"):
        raise ValueError("the K/M ablation is chosen on validation only (D-31)")
    prefix = base.get("name", Path(base["train_config"]).stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for k in ks:
        for m in ms:
            name = f"{prefix}_k{k}_m{m}"
            cfg = dict(base) | {"k": k, "n_members": m, "name": name, "out": f"runs/eval/{name}/{base['split']}"}
            doc = tomlkit.document()
            doc.add(tomlkit.comment(f"M3-05 grid cell K = {k}, M = {m}; written by nhabe.models.a_ablation"))
            for key, v in cfg.items():
                doc[key] = v
            path = out_dir / f"{name}.toml"
            path.write_text(tomlkit.dumps(doc))
            paths.append(path)
    return paths


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("base", type=Path)
    p.add_argument("--out", type=Path, default=Path("configs/eval/a_abl"))
    args = p.parse_args()
    for path in grid_configs(tomlkit.parse(args.base.read_text()).unwrap(), args.out):
        print(path)


if __name__ == "__main__":
    main()
