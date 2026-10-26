# STLDM, vendored

- Source: https://github.com/sqfoo/stldm_official, commit `49b2348` ("Update resize function"), MIT licence (LICENSE).
- Pinned (D-35, SPEC §7.7) because HEAD imports a file that does not exist.
- Copied: the `stldm/` package only. Not copied: training script, HKO-7/SEVIR/MeteoNet data loaders, evaluation.
- Changed: `stldm/__init__.py` imports nothing (upstream version kept as `__init__.upstream.py.txt`), so the
  package loads without `huggingface_hub`. No other file is modified.
- Used through `nhabe/models/stldm.py` (shared training loop, Nha Be data) and its forecaster adapter.
