# NBCast

Rainfall nowcasting for the Nhà Bè weather radar in Ho Chi Minh City. This is the code for my graduation
thesis at HCMUT (2026), "Short-term rainfall forecasting based on radar imagery".

The model looks at the last 9 radar frames (90 minutes) and predicts the next 20, one every 10 minutes, so up
to 3 hours ahead. Each frame covers 512 x 512 km at 1 km resolution, in mm/h. I focus on heavy rain
(10 mm/h and above) between 70 and 180 minutes ahead, which is where simple extrapolation stops working.

## The model

NBCast is three SimVP-v2 networks trained with different seeds and merged with probability matching. Each
network:

- is trained with an L1 loss weighted toward heavy rain, plus a small spectral (FACL) term;
- also gets the time of day, the season and three climatology maps as inputs;
- has a second head that predicts the probability of rain above each threshold.

The rain/no-rain threshold is tuned separately for each lead time on the validation set. In the configs, the
final run is called `b1_ctx_facl_ens`.

Baselines:

- persistence;
- pysteps: Lucas-Kanade, S-PROG and STEPS;
- NowcastNet: the pretrained model, and a version I fine-tuned on this radar;
- STLDM;
- Earthformer.

Some ideas did not help and are discussed in the thesis: a flow-matching head, Doppler velocity, column-max
input, Himawari satellite data, and NowcastNet's evolution network used as a prior.

## Results

The test set covers April to June 2023: 4,230 cases, scored once after every model was frozen. The score is
the mean CSI for rain at or above 10 mm/h, from +70 to +180 min. Each model uses its own threshold for each
lead time, picked on the validation set.

| Model | CSI ≥ 10 mm/h, +70 to +180 min |
|---|---|
| NBCast | 0.067 |
| NowcastNet, fine-tuned | 0.043 |
| NowcastNet, pretrained (2 km) | 0.035 |
| NowcastNet, pretrained | 0.025 |
| pysteps LK | 0.019 |
| pysteps S-PROG | 0.018 |
| Persistence | 0.017 |

The absolute numbers are low because placing heavy rain exactly 1 to 3 hours ahead is hard.

At a fixed 10 mm/h threshold, NBCast and the fine-tuned NowcastNet score about the same. The gap comes from
tuning the threshold for each lead time.

STEPS, STLDM and Earthformer were only scored on the validation set (`docs/results/thesis_final.md`). The full
test tables, with confidence intervals, are in `docs/results/thesis_test.md`.

One forecast takes about 1.4 s and 4 GB of VRAM on an RTX 3060.

## Layout

```
nhabe/data           radar frames to rain rate, masks, clutter map, train/val/test split
nhabe/eval           scoring: CSI, FSS, bootstrap confidence intervals, reports
nhabe/forecasters    baselines (persistence, pysteps, NowcastNet)
nhabe/models         SimVP-v2, NBCast parts, NowcastNet fine-tuning
nhabe/train          training loop
configs/             one TOML file per training, evaluation or report run
tools/               radar_prep.py (raw IRIS archives to PNG frames), radar viewer
docs/results/        generated result reports
tests/               pytest
```

## Running it

Requirements:

- Python 3.10;
- PyTorch 2.8 and pysteps 1.18 (the full list is in `pyproject.toml`);
- a GPU: everything was trained on a single RTX 3060 12 GB.

```bash
python -m nhabe train configs/train/b1_ctx_facl.toml
python -m nhabe eval configs/eval/b1_ctx_facl_ens_val.toml
python -m nhabe report configs/report/thesis_test.toml
pytest -m "not gpu"
```

The radar data (Nhà Bè, 07/2020 to 06/2023) is not included in this repo.

## Credits

- NowcastNet is used through the rewritten `nowcastnet` package.
- STLDM and Earthformer are vendored under `third_party/`, with their licences.
- The SimVP-v2 code follows OpenSTL.
