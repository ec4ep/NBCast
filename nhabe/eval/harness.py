"""Scores a forecaster on a list of cases (SPEC §5): read, predict, check the contract, count per day,
then write metrics.json, daily_counts.npz and meta.json — the only source of thesis numbers (C4)."""

from __future__ import annotations

import datetime as dt
import json
import math
import platform
import time
import warnings
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path

import numpy as np

from nhabe.data.reader import EventReader
from nhabe.data.splits import TestSplitError
from nhabe.forecasters.base import ForecastContractError, Forecaster, case_seed, check_output
from nhabe.paths import REPO, assert_writable

from .contingency import DailyCounts, DailySums, calendar_days, contingency, primary_endpoint, scores
from .ensemble import (
    brier_sums,
    crps_sums,
    exceedance_probability,
    pmm,
    rankhist_counts,
    reliability_counts,
    spread_skill_ratio,
    spread_skill_sums,
)
from .protocol import THRESHOLDS
from .provenance import cases_hash, eval_config_hash, sha256_json
from .qm import event_histogram, p_qm, qm_histograms
from .spatial import (
    ACCUM_THRESHOLDS_MM,
    FSS_SCALES,
    POOL_KERNELS,
    accumulation_abs_error,
    accumulation_contingency,
    fss_from_sums,
    fss_sums,
    pooled_contingency,
)
from .spectral import RAPSD_LEADS, RAPSD_SIDE, rapsd_pair

TEST_ACCESS_LOG = REPO / "runs" / "test_access.log"


PROB_THRESHOLDS = (5.0, 10.0, 20.0)  # exceedance probabilities (B's head, ensemble member fractions)


def deterministic_product(y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The field scored by categorical metrics: the forecast itself, or the PMM of an ensemble (D-32)."""
    return y[0] if y.shape[0] == 1 else pmm(y, mask)


def _rapsd(field: np.ndarray, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    side = min(RAPSD_SIDE, *field.shape[-2:])
    return np.stack([np.stack(rapsd_pair(field[lead - 1], obs[lead - 1], mask[lead - 1], side))
                     for lead in RAPSD_LEADS])


def _exceedance_terms(case: str, forecaster: Forecaster, obs: np.ndarray, mask: np.ndarray) -> list:
    """D-34: Brier and reliability of B's exceedance probabilities (K, leads, H, W) at its own thresholds."""
    probs, thresholds = forecaster.exceedance_probs, tuple(forecaster.exceedance_thresholds)
    want = (len(thresholds), *obs.shape)
    if not isinstance(probs, np.ndarray) or probs.shape != want or not np.isfinite(probs).all() \
            or probs.min() < 0 or probs.max() > 1:
        got = getattr(probs, "shape", type(probs).__name__)
        raise ForecastContractError(f"{forecaster.name} on case {case}: exceedance_probs must be finite, in [0, 1], "
                                    f"shape {want}; got {got}")
    return _probability_terms(probs.transpose(1, 0, 2, 3), thresholds, obs, mask)


def _probability_terms(p: np.ndarray, thresholds: tuple[float, ...], obs: np.ndarray, mask: np.ndarray) -> list:
    """Brier and reliability sums of exceedance probabilities p (leads, K, H, W): B's head or member fractions."""
    return [("full", "exc_brier", brier_sums(p, obs, mask, thresholds)),
            ("full", "exc_reliability", reliability_counts(p, obs, mask, thresholds)),
            ("attr", "exceedance_thresholds", thresholds)]


def _full_summary(sums: DailySums, split: str) -> dict:
    with np.errstate(invalid="ignore", divide="ignore"):
        accum, accum_abs = sums.total("accum"), sums.total("accum_abs")
        out = {
            "pooled": {str(k): {name: _jsonable(scores(sums.total(f"pooled{k}"))[name]) for name in ("csi", "bias")}
                       for k in POOL_KERNELS},
            "fss": _jsonable(fss_from_sums(sums.total("fss"))), "fss_scales_px": list(FSS_SCALES),
            "accum_1h": {"thresholds_mm": list(ACCUM_THRESHOLDS_MM), "csi": _jsonable(scores(accum)["csi"]),
                         "mae_mm": _jsonable(accum_abs[:, 0] / accum_abs[:, 1])},
        }
        if "exc_brier" in sums.arrays:
            brier = sums.total("exc_brier")
            out["exceedance"] = {"thresholds_mm_h": list(sums.exceedance_thresholds),
                                 "brier": _jsonable(brier[..., 0] / brier[..., 1])}
        if "rapsd" in sums.arrays:
            psd = sums.total("rapsd")
            out |= {"rapsd_leads": list(RAPSD_LEADS), "rapsd_ratio": _jsonable(psd[:, 0] / psd[:, 1])}
        if "rapsd_member1" in sums.arrays:
            psd = sums.total("rapsd_member1")
            out["rapsd_member1_ratio"] = _jsonable(psd[:, 0] / psd[:, 1])
    if split.startswith("val"):  # D-30: on val the map is fitted on the scored cases themselves
        hist = sums.total("qm_hist")
        out["P_QM_in_sample"] = p_qm(hist, hist, sums.total("qm_events"), fit_split=split)
    return out


def _ensemble_terms(case: str, y: np.ndarray, obs: np.ndarray, mask: np.ndarray) -> list[tuple[str, np.ndarray]]:
    prob = exceedance_probability(y, PROB_THRESHOLDS)
    return [("crps_fair", crps_sums(y, obs, mask, fair=True)),
            ("rank_hist", rankhist_counts(y, obs, mask, np.random.default_rng(case_seed(case)))),
            ("spread_skill", spread_skill_sums(y, obs, mask)),
            ("brier", brier_sums(prob, obs, mask, PROB_THRESHOLDS)),
            ("reliability", reliability_counts(prob, obs, mask, PROB_THRESHOLDS)),
            ("member_counts", np.stack([contingency(m, obs, mask) for m in y]))]


# ------------------------------------------------------------------ per-case terms (sequential or parallel)
#
# A case contributes a list of (target, name, value) terms: target "daily" (the contingency table), "full", "extras"
# or "attr" (a DailySums attribute). Terms are always applied in case_ids order, so with workers the per-day float
# sums are added in exactly the sequential order and every output is identical (C5).


def _field_terms(case: str, d: np.ndarray, obs: np.ndarray, mask: np.ndarray, *, full: bool,
                 spectra: bool) -> list[tuple[str, str, object]]:
    """Terms that need only the scored field d: contingency and the SPEC §5.2 sums (the costly part, ~3.5 s)."""
    terms: list[tuple[str, str, object]] = [("daily", "table", contingency(d, obs, mask))]
    if full:
        for k in POOL_KERNELS:
            terms.append(("full", f"pooled{k}", pooled_contingency(d, obs, mask, k)))
        terms += [("full", "fss", fss_sums(d, obs, mask)),
                  ("full", "accum", accumulation_contingency(d, obs, mask)),
                  ("full", "accum_abs", accumulation_abs_error(d, obs, mask)),
                  ("full", "qm_hist", qm_histograms(d, obs, mask)),
                  ("full", "qm_events", event_histogram(d, obs, mask))]
        if spectra:  # power summed over cases; the report divides forecast by observed power
            terms.append(("full", "rapsd", _rapsd(d, obs, mask)))
    return terms


def _member_terms(case: str, forecaster: Forecaster, y: np.ndarray, obs: np.ndarray, mask: np.ndarray, *,
                  full: bool, spectra: bool, extras: bool) -> list[tuple[str, str, object]]:
    """Terms that need the members y or the forecaster's own outputs (kept in the process that predicted)."""
    terms: list[tuple[str, str, object]] = []
    if full:
        if getattr(forecaster, "exceedance_probs", None) is not None:
            terms += _exceedance_terms(case, forecaster, obs, mask)
        elif y.shape[0] > 1:  # SPEC §5.2: member fractions, on every split
            terms += _probability_terms(exceedance_probability(y, PROB_THRESHOLDS), PROB_THRESHOLDS, obs, mask)
        if spectra and y.shape[0] > 1:  # the PMM itself smooths: also one member's spectrum
            terms.append(("full", "rapsd_member1", _rapsd(y[0], obs, mask)))
    if extras:
        if y.shape[0] > 1:
            terms += [("extras", n, v) for n, v in _ensemble_terms(case, y, obs, mask)]
        else:  # D-32: CRPS of one member = absolute error, so ensembles and deterministic models pair on it
            terms.append(("extras", "crps_fair", crps_sums(y, obs, mask, fair=True)))
    return terms


def _apply(case: str, terms: Sequence[tuple[str, str, object]], daily: DailyCounts, full: DailySums | None,
           extras: DailySums | None, groups: Mapping[str, str] | None,
           by_group: dict[str, DailyCounts] | None) -> None:
    for target, name, value in terms:
        if target == "daily":
            daily.add_case(case, value)
            if by_group is not None:
                by_group[groups[case]].add_case(case, value)
        elif target == "attr":
            setattr(full, name, value)
        else:
            (full if target == "full" else extras).add_case(case, name, value)


def _predict(forecaster: Forecaster, reader: EventReader, case: str):
    ev = reader.load(case)
    y = forecaster.predict(ev.x.copy(), event_id=case, seed=case_seed(case))
    y = check_output(forecaster.name, case, y, n_members=forecaster.n_members, shape_hw=ev.x.shape[-2:])
    return ev, y, deterministic_product(y, ev.eval_mask)


_WORKER: dict = {}  # state of a spawned worker, set once by its initializer


def _init_worker(state: dict) -> None:
    _WORKER.clear()
    _WORKER.update(state)


def _field_job(job: tuple) -> list:
    case, d, obs, mask, full, spectra = job
    return _field_terms(case, d, obs, mask, full=full, spectra=spectra)


def _case_job(case: str) -> tuple[list, list[str]]:
    """Chunk mode: a CPU forecaster living in the worker predicts and scores one case."""
    w = _WORKER
    f = w["forecaster"]
    ev, y, d = _predict(f, w["reader"], case)
    terms = _field_terms(case, d, ev.y, ev.eval_mask, full=w["full"], spectra=w["spectra"])
    terms += _member_terms(case, f, y, ev.y, ev.eval_mask, full=w["full"], spectra=w["spectra"],
                           extras=w["extras"])
    return terms, list(getattr(f, "degenerate", None) or [])


def _pool(workers: int, state: dict | None = None):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    # spawn, not fork: the parent may hold CUDA state that a forked child must not inherit
    return ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init_worker,
                               initargs=(state or {},))


def score_cases(forecaster: Forecaster, reader: EventReader, case_ids: Sequence[str],
                calendar: Sequence[dt.date], extras: DailySums | None = None, log_every: int = 100, *,
                full: DailySums | None = None, spectra: bool = False, groups: Mapping[str, str] | None = None,
                by_group: dict[str, DailyCounts] | None = None, workers: int = 1) -> DailyCounts:
    """Contingency per day; for an ensemble also the D-32 sums in `extras`, and the SPEC §5.2 sums in `full`
    (both optional: training validation needs the counts only).

    workers > 1 gives identical results faster, because terms are applied in case_ids order:
    - a forecaster with `cpu_parallel = True` (pysteps, persistence) is copied into each worker, which predicts
      and scores whole cases;
    - any other forecaster (GPU models) predicts here while the workers compute the field metrics of cases
      already predicted (at most 2 x workers cases in flight, ~45 MB each); member terms stay here.
    Workers are spawned, so they re-import the calling script: a script calling this with workers > 1 must guard
    its entry point with `if __name__ == "__main__":` (`python -m nhabe eval` does), or the workers die at start.
    """
    daily = DailyCounts(calendar)
    flags = {"full": full is not None, "spectra": spectra, "extras": extras is not None}
    t0 = time.monotonic()

    def progress(i: int) -> None:
        if log_every and (i % log_every == 0 or i == len(case_ids)):
            print(f"  {forecaster.name}: {i}/{len(case_ids)} cases, {(time.monotonic() - t0) / i:.2f} s/case",
                  flush=True)

    if workers <= 1:
        for i, case in enumerate(case_ids, 1):
            ev, y, d = _predict(forecaster, reader, case)
            terms = _field_terms(case, d, ev.y, ev.eval_mask, full=flags["full"], spectra=spectra)
            terms += _member_terms(case, forecaster, y, ev.y, ev.eval_mask, **flags)
            _apply(case, terms, daily, full, extras, groups, by_group)
            progress(i)
        return daily

    if getattr(forecaster, "cpu_parallel", False):
        degenerate: list[str] = []
        with _pool(workers, {"forecaster": forecaster, "reader": reader} | flags) as ex:
            results = ex.map(_case_job, case_ids, chunksize=4)
            for i, (case, (terms, deg)) in enumerate(zip(case_ids, results, strict=True), 1):
                _apply(case, terms, daily, full, extras, groups, by_group)
                degenerate += [c for c in deg if c not in degenerate]
                progress(i)
        if hasattr(forecaster, "degenerate"):
            forecaster.degenerate = sorted(set(forecaster.degenerate) | set(degenerate))
        return daily

    from collections import deque

    pending: deque = deque()
    done = 0
    with _pool(workers) as ex:
        def drain(limit: int) -> None:
            nonlocal done
            while len(pending) > limit:
                case, member_terms, fut = pending.popleft()
                _apply(case, fut.result() + member_terms, daily, full, extras, groups, by_group)
                done += 1
                progress(done)

        for case in case_ids:
            ev, y, d = _predict(forecaster, reader, case)
            member_terms = _member_terms(case, forecaster, y, ev.y, ev.eval_mask, **flags)
            pending.append((case, member_terms,
                            ex.submit(_field_job, (case, d, ev.y, ev.eval_mask, flags["full"], spectra))))
            drain(2 * workers)
        drain(0)
    return daily


def require_test_access(model: str, split: str, *, frozen: bool, deployed: str, log: Path) -> None:
    """D-31: test scoring only for a frozen model from committed code (D-17), each access logged."""
    if not split.startswith("test"):
        return
    if not frozen:
        raise TestSplitError(f"{model}: split {split!r} needs a frozen config (frozen = true, D-31)")
    stamp = deployed.split()
    if not stamp or stamp[0] == "no-commit" or stamp[0].endswith("-dirty"):
        raise TestSplitError(f"{model}: split {split!r} needs committed, clean code; DEPLOYED = {deployed!r}")
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as fh:
        fh.write(f"{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}\t{model}\t{split}\t{deployed}\n")


def _jsonable(a: np.ndarray | float) -> object:
    """Nested lists with NaN -> null (JSON has no NaN)."""
    def clean(v):
        if isinstance(v, list):
            return [clean(u) for u in v]
        return None if isinstance(v, float) and math.isnan(v) else v
    return clean(np.asarray(a).tolist())


def _ensemble_summary(extras: DailySums, n_members: int) -> dict:
    """D-32 numbers of an ensemble: fair CRPS, rank histogram, spread/skill, Brier, member-averaged CSI; of a
    deterministic model on *_indep, the CRPS alone (its absolute error)."""
    crps = extras.total("crps_fair")
    out: dict = {"n_members": n_members, "crps_fair": _jsonable(crps[:, 0] / crps[:, 1])}
    if "rank_hist" not in extras.arrays:
        return out
    ss, brier = extras.total("spread_skill"), extras.total("brier")
    member_csi = np.stack([scores(c)["csi"] for c in extras.total("member_counts")])
    rank = extras.total("rank_hist").astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN cells (no event at that lead/threshold)
        return out | {
            "prob_thresholds_mm_h": list(PROB_THRESHOLDS),
            "spread_skill": _jsonable(spread_skill_ratio(ss, n_members)),
            "rank_hist": _jsonable(rank / rank.sum(axis=1, keepdims=True)),
            "brier": _jsonable(brier[..., 0] / brier[..., 1]),
            "member_mean_csi": _jsonable(np.nanmean(member_csi, axis=0)),
        }


def evaluate(forecaster: Forecaster, reader: EventReader, case_ids: Sequence[str], split: str, out_dir: Path, *,
             provenance: Mapping[str, str], deployed: str, frozen: bool = False,
             writable_roots: Sequence[Path] | None = None, test_log: Path = TEST_ACCESS_LOG,
             groups: Mapping[str, str] | None = None, workers: int = 1) -> dict:
    """`groups` (case -> group, e.g. life-cycle stage, D-39) adds per-group daily counts for stratified scores.
    `workers` only changes the speed (score_cases), never a number; it is recorded in meta.json."""
    if groups is not None:
        missing = [c for c in case_ids if c not in groups]
        if missing:
            raise KeyError(f"{len(missing)} cases have no group, e.g. {missing[:3]}")
    require_test_access(forecaster.name, split, frozen=frozen, deployed=deployed, log=test_log)
    out = assert_writable(out_dir, writable_roots)
    out.mkdir(parents=True, exist_ok=True)

    # D-32: ensemble metrics (CRPS, rank histogram, spread/skill, Brier, member CSI) on the *_indep subsets
    # only; on the full split an ensemble is scored through its PMM alone (they cost ~2x the forecast itself).
    indep = split.endswith("_indep")
    extras = DailySums(calendar_days(split)) if indep else None
    full = DailySums(calendar_days(split))
    by_group = None if groups is None else {g: DailyCounts(calendar_days(split))
                                            for g in sorted({groups[c] for c in case_ids})}
    daily = score_cases(forecaster, reader, case_ids, calendar_days(split), extras, full=full, spectra=indep,
                        groups=groups, by_group=by_group, workers=workers)
    total = daily.total()
    metrics = {
        "model": forecaster.name, "split": split, "n_cases": len(case_ids), "thresholds_mm_h": list(THRESHOLDS),
        "P": primary_endpoint(total), "scores": {k: _jsonable(v) for k, v in scores(total).items()},
    }
    if by_group is not None:
        n = {g: sum(groups[c] == g for c in case_ids) for g in by_group}
        metrics["by_group"] = {g: {"n_cases": n[g], "P": primary_endpoint(dc.total())} for g, dc in by_group.items()}
        np.savez_compressed(out / "daily_counts_by_group.npz", days=np.array([d.isoformat() for d in daily.days]),
                            **{g: dc.counts for g, dc in by_group.items()})
    if full.arrays:
        metrics["full"] = _full_summary(full, split)
        full.save(out / "daily_sums.npz")
    if extras is not None and extras.arrays:
        metrics["ensemble"] = _ensemble_summary(extras, forecaster.n_members)
        extras.save(out / "daily_ensemble_sums.npz")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, sort_keys=True) + "\n")
    daily.save(out / "daily_counts.npz")
    meta = dict(provenance) | {
        "cases": cases_hash(case_ids), "eval_config": eval_config_hash(reader.mask_cfg),
        "model": forecaster.name, "n_members": forecaster.n_members, "split": split, "frozen": frozen,
        # cases where the adapter fell back to a zero forecast (pysteps degenerate cascade); reported, not hidden
        "degenerate_cases": sorted(getattr(forecaster, "degenerate", None) or []),
        "groups": None if groups is None else sha256_json({c: groups[c] for c in sorted(case_ids)}),
        "deployed": deployed, "host": platform.node(), "workers": workers,
        "versions": {p: metadata.version(p) for p in ("numpy", "pysteps", "torch") if _installed(p)},
        "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    return metrics


def _installed(package: str) -> bool:
    try:
        metadata.version(package)
    except metadata.PackageNotFoundError:
        return False
    return True
