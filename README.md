# rainfall-forecast — short-term rainfall forecasting based on radar imagery

Code of a master's thesis: **"Short-term rainfall forecasting based on radar imagery"** (D-18), for the Nhà Bè
weather radar (southern Vietnam). "Short-term" means 0–3 h ahead from radar images only: 9 input frames → 20
forecast frames, 10 min apart, on a 512 × 512 km grid at 1 km, rain rate in mm/h (D-10).

The thesis builds a new model (B: physics prior + residual network; A: B + a flow-matching head; C: A + Doppler
velocity) and compares it fairly with persistence, pysteps (LK, S-PROG, STEPS), NowcastNet (zero-shot and
fine-tuned), SimVP-v2 and STLDM: same cases, same masks, one scoring script.

Decisions are in `DECISIONS-nhabe-nowcast.md` (highest authority), the design in `docs/specs/SPEC-nhabe-nowcast.md`,
the quality bar in `CONSTRAINTS.md`, the plan in `docs/specs/TASKS-nhabe-nowcast.md`.

## Layout

```
nhabe/
  data/         radar frames -> mm/h, masks, clutter map, split manifest, importance sampling, CD2 velocity
  eval/         the one scorer: contingency, FSS, pooled CSI, RAPSD, ensemble scores, bootstrap, reports,
                life-cycle stages, speed, showcase figures
  forecasters/  the Forecaster contract and baselines (persistence, pysteps, NowcastNet zero-shot)
  models/       SimVP-v2, model B/A/C parts, NowcastNet fine-tuning, STLDM wrapper, evolution operator
  train/        the shared training loop and the model registry
configs/        eval/ train/ report/ TOML files, one per run
scripts/        sync to the GPU host, background runs, the GPU queue, status, result fetching, floor guard
tools/          radar_prep (IRIS archives -> 1 km PNG frames), radar viewer, early experiments
meta/           committed data artefacts: split manifests, clutter map, sampler metadata, monthly report, showcase
third_party/    vendored STLDM (MIT, pinned commit, see third_party/stldm/VENDORED.md)
docs/           specs, ADRs, handoff notes, thesis notes, results (docs/results)
tests/          pytest; `-m gpu` marks tests that need the GPU host (weights, real data, CUDA)
```

## Setup

Experiments run on one GPU host (RTX 3060 12 GB, shared desktop). Python 3.10 with the environment pinned in
`pyproject.toml` (torch 2.8, pysteps 1.18.0, numpy 2.2.6, OpenCV 4.12, scipy 1.15.3). On the GPU host the
existing virtual environment of the NowcastNet library is used, so `import nowcastnet` works; the radar data are
read-only there. The laptop holds the canonical repository and has no numerical stack: tests run on the host.

```bash
bash scripts/sync_gpu.sh --dry-run     # see what would change on the GPU host
bash scripts/sync_gpu.sh               # mirror code (and meta/) to the host; writes DEPLOYED (git describe + code sha)
ssh <gpu-host> 'cd ~/nhabe-nowcast && $PY -m pytest -q -m "not gpu"'
```

`$PY` is the Python of that environment. Never write into the data directory or the NowcastNet weights.

## Workflow

1. **Sync** the committed code: `scripts/sync_gpu.sh`.
2. **Run** on the GPU host:
   - one background job: `bash scripts/run_bg.sh <run-name> -- $PY -m nhabe train configs/train/<run>.toml`
     (refuses when the GPU is busy or the weights changed);
   - or the unattended queue: `bash scripts/gpu_queue.sh start`, jobs in `runs/queue/jobs.txt`.
3. **Commands** (`python -m nhabe ...`):

   | command | what it does |
   |---|---|
   | `train <config>` | trains with the shared loop; checkpoint chosen on all validation cases |
   | `eval <config>` | scores one model on one split; writes `runs/eval/<model>/<split>/metrics.json` |
   | `report <config>` | milestone report (tables, paired bootstrap CIs) from run directories |
   | `check-results <config>` | regenerates a report and diffs it against `docs/results` |
   | `freeze <config>` | pins checkpoints and writes the test configs (one test scoring per model) |
   | `export-thesis <report>` | thesis CSV + PNG from a report JSON |

   Data artefacts: `python -m nhabe.data split|clutter-stats|clutter|sampler|monthly|velocity-subset`;
   speed: `python -m nhabe.eval.speed`; showcase: `python -m nhabe.eval.showcase select|export|figures`.
4. **Fetch** a report to the laptop: `bash scripts/fetch_results.sh <name>` → `docs/results/`.
5. **Watch**: `bash scripts/status.sh --remote` (queue, training runs, evaluations, RAM/GPU).

## Rules that protect the results

- **Validation only for every choice.** Hyperparameters, checkpoints and tuning grids are chosen on `val`;
  the data layer refuses the test split for training and selection (C7).
- **Test is scored once** per frozen model (`frozen = true`, logged in `runs/test_access.log`), after the
  freeze (D-31).
- **One scorer.** Every number in the thesis comes from `python -m nhabe eval` and reports regenerated from
  `docs/results` (`check-results`, C4); no number is computed by hand or in a notebook.
- **Provenance.** Each run records the code stamp, config, seed, split manifest, clutter map and checkpoint
  hashes; reports refuse to pair runs whose provenance differs (C13).
- **Fair budget.** Same cases, masks, crop sampling and 12 GPU-hour cap per main run (D-10, D-27).
- `bash scripts/floor_guard.sh` must be clean before a commit (no silent suppressions, skipped tests or
  removed assertions).

## Data in one paragraph

Nhà Bè radar (C-band, IRIS) archives from 07/2020 to 06/2023 are converted by `tools/radar_prep.py` into 10-min
512² PNG frames; the stream used everywhere is `NHB_CD1_hyb` (0.5° PPI, blocked sector filled from the column
maximum, D-13). Cases are every covered 29-frame window starting at :00/:30 (D-28): train 30,380, val 3,373,
test 4,230, split by UTC day with buffer days (D-14). Details: `docs/thesis-notes/methods-data.md`.

## Licence and credits

Thesis code by the author. NowcastNet is used through the `nowcastnet` package (rewritten implementation);
STLDM is vendored under its MIT licence; SimVP-v2 follows OpenSTL (cited in the code).
