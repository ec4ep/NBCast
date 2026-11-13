# Earthformer, vendored

- Source: https://github.com/amazon-science/earth-forecasting-transformer, commit `7732b03` (2023-07-16),
  Apache-2.0 licence (LICENSE).
- Copied: `src/earthformer/__init__.py`, `src/earthformer/cuboid_transformer/{__init__,cuboid_transformer,
  cuboid_transformer_patterns,utils}.py` and `src/earthformer/utils/registry.py` (the model only). Not copied:
  training scripts, pytorch-lightning modules, apex helpers, datasets, the rest of `earthformer/utils/`.
- Changed: nothing. `earthformer/utils/__init__.py` is empty upstream as well, so importing `registry` does not
  pull in the lightning-dependent utilities.
- Used through `nhabe/models/earthformer.py` (D-71: Earthformer baseline, cfg_sevir.yaml architecture, shared
  training loop on whole 512² frames, Nha Be data).
