"""Rerun every MMD perturbation comparison with the standard and the unbiased perturbation estimator.

Plan: docs/unbiased-perturbation-mmd-plan.md.

In the perturbation study the perturbed window Y is built from the reference window X,
so the cross term C of the standard unbiased estimator includes each event compared
with its own perturbed copy (a matched pair). The unbiased perturbation estimator
computes C over the unmatched pairs only:

    C = (sum of k over all n*m pairs - sum of k over the p matched pairs) / (n*m - p)

A and B are unchanged. With no matched pairs (p = 0) it equals the standard estimator.

The matched pairs are known from how each perturbation builds Y:
    spatial_offset, spatial_scaling, spatial_jitter  event i of X with event i of Y
    subsampling       each kept event with its source (same seeded draw)
    uniform_noise     the first n events of Y with X; noise events unmatched
    temporal_offset   events present in both windows, by position in the recording

Both estimators come from one call of the unchanged mmd_analysis per comparison, and
are written to separate folders in the original results.csv format:

    output/perturbation/unbiased_perturbation_mmd_<run_id>/
        run_config.yaml  log.txt
        standard/<perturbation>_summary.csv
        standard/<trial>/<perturbation>/results.csv summary.csv windows.csv run_config.yaml
        unbiased/...     same layout; results.csv adds n_matched_pairs, matched_mean_kernel

Windows, sweeps, seeds and random draws are those of the source runs. Every
comparison is checked: the standard estimate must reproduce the recorded
distance_squared, and the matched pairs must agree with the perturbed window. A failed
check stops that perturbation on that recording, is logged, and the run moves on. No
existing file is changed.

A source run made without MMD (SWD and Chamfer only) has no recorded values, so the first
check is skipped for it, and the log and run_config.yaml say so. Scaling also checks that
the source run used the same disk centre.

    python experiments/unbiased_perturbation_mmd.py                      full run
    python experiments/unbiased_perturbation_mmd.py --max-windows 3      smoke test
    python experiments/unbiased_perturbation_mmd.py --resume <run_dir>   continue a run
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))
from common import MIN_EVENTS, ResultWriter, Stream, Trial, load_config  # noqa: E402
from perturbation_methods import METHODS, TemporalOffset  # noqa: E402
from perturbation_shared import (plan_windows, prepare_window, summarize_distances,  # noqa: E402
                                 window_rng)
from event_analysis_toolbox.mmd import mmd_analysis  # noqa: E402

PERTURBATION_DIR = ROOT / "output/perturbation"
SOURCES = {
    "subsampling": "sampling_noise_20260921_210141_079777",
    "uniform_noise": "sampling_noise_20260921_210141_079777",
    "temporal_offset": "temporal_20260923_175125_279651",
    "spatial_offset": "spatial_20260922_181016_100519",
    "spatial_scaling": "scaling_20261223_192609_516894",  # corrected disk centre
    "spatial_jitter": "spatial_20260922_181016_100519",
}
ORDER = list(SOURCES)  # cheapest and most needed first, so a partial run is useful
TRIALS = [f"optical_chopper_data_f{i}" for i in range(1, 6)]
KERNELS = {"mmd_rbf03": 3, "mmd_rbf15": 15, "mmd_rbf75": 75}
TARGET_SIMILARITY = 0.5
ESTIMATORS = ("standard", "unbiased")
REPRODUCTION_TOLERANCE = 1e-9
KEY = ["window_index", "magnitude", "metric"]


# --- Matched pairs ---

def matched_pairs(method, window, magnitude: float, modified: np.ndarray, seed: int):
    """Indices (in X, in Y) of every event of Y that was built from an event of X.

    Each case also checks that the pairing agrees with the perturbed window.
    """
    x = window.points
    n, m = len(x), len(modified)
    name = method.name
    if name in ("spatial_offset", "spatial_scaling", "spatial_jitter"):
        if m != n:
            raise RuntimeError(f"{name}: perturbed window has {m} events, reference {n}")
        if not np.array_equal(x[:, 2], modified[:, 2]):
            raise RuntimeError(f"{name}: timestamps changed, so event order is not preserved")
        index = np.arange(n)
        return index, index
    if name == "subsampling":
        rng = window_rng(seed, name, window)
        kept = np.sort(rng.permutation(n)[:int(round(magnitude * n))])
        if not np.array_equal(x[kept], modified):
            raise RuntimeError("subsampling: kept indices do not reproduce the perturbed window")
        return kept, np.arange(m)
    if name == "uniform_noise":
        if not np.array_equal(modified[:n], x):
            raise RuntimeError("uniform_noise: the first n events are not the reference events")
        index = np.arange(n)
        return index, index
    if name == "temporal_offset":
        shift = TemporalOffset.shift_us(magnitude, window.trial.rotation_period_us)
        t = window.real.t
        low_x, high_x = np.searchsorted(t, [window.start_us, window.end_us])
        low_y, high_y = np.searchsorted(t, [window.start_us + shift, window.end_us + shift])
        if high_x - low_x != n or high_y - low_y != m:
            raise RuntimeError("temporal_offset: window sizes do not match the recording indices")
        shared = np.arange(max(low_x, low_y), min(high_x, high_y))
        index_x, index_y = shared - low_x, shared - low_y
        time_shift = shift / window.scales.get("t", 1)
        if not (np.array_equal(x[index_x, :2], modified[index_y, :2])
                and np.allclose(x[index_x, 2] - modified[index_y, 2], time_shift, atol=1e-9)):
            raise RuntimeError("temporal_offset: shared events do not agree between the windows")
        return index_x, index_y
    raise ValueError(f"no pairing rule for {name}")


# --- Both estimators from one MMD call ---

def both_estimates(x, y, index_x, index_y, mmd_config) -> dict:
    """Per kernel: standard and unbiased perturbation MMD^2, and the matched-pair figures."""
    result = mmd_analysis(
        x, y,
        kernels=[{"rbf_kernel_max_distance": d, "rbf_kernel_target_similarity": TARGET_SIMILARITY}
                 for d in KERNELS.values()],
        biased=False, backend=mmd_config["backend"], chunk_size=mmd_config["chunk_size"],
        progress=False,
    )
    n, m, p = len(x), len(y), len(index_x)
    squared_gap = np.sum((x[index_x] - y[index_y]) ** 2, axis=1)
    estimates = {}
    for key, kernel in zip(KERNELS, result["kernels"]):
        sums = kernel["kernel_sums"]
        matched = float(np.exp(-kernel["gamma"] * squared_gap).sum())
        unbiased = (sums["a"] / (n * (n - 1)) + sums["b"] / (m * (m - 1))
                    - 2.0 * (sums["cross"] - matched) / (n * m - p))
        estimates[key] = {"standard": kernel["mmd_squared"], "unbiased": unbiased,
                          "n_matched_pairs": p, "matched_mean_kernel": matched / p if p else np.nan}
    return estimates


def metric_rows(info, n, m, estimates):
    """Rows in the original results.csv format, one list per estimator."""
    rows = {name: [] for name in ESTIMATORS}
    for key in KERNELS:
        for name in ESTIMATORS:
            if estimates is None:
                squared, status = np.nan, "insufficient_events"
            else:
                squared = estimates[key][name]
                status = "ok" if np.isfinite(squared) else "nonfinite_distance"
            row = {**info, "metric": key, "n_events_a": n, "n_events_b": m,
                   "distance": float(np.sqrt(max(squared, 0.0))) if np.isfinite(squared) else np.nan,
                   "distance_squared": squared, "status": status}
            if name == "unbiased":
                row["n_matched_pairs"] = estimates[key]["n_matched_pairs"] if estimates else np.nan
                row["matched_mean_kernel"] = estimates[key]["matched_mean_kernel"] if estimates else np.nan
            rows[name].append(row)
    return rows


# --- Source runs ---

def source_arguments(perturbation: str) -> tuple[SimpleNamespace, dict]:
    config = yaml.safe_load(open(PERTURBATION_DIR / SOURCES[perturbation] / "run_config.yaml"))
    return SimpleNamespace(**config["arguments"]), config


def recorded_values(perturbation: str, trial: str) -> dict:
    """Recorded distance_squared for each (window, magnitude, kernel) of the source run."""
    path = PERTURBATION_DIR / SOURCES[perturbation] / trial / perturbation / "results.csv"
    frame = pd.read_csv(path, usecols=KEY + ["distance_squared"])
    frame = frame[frame.metric.isin(KERNELS)]
    return {(int(w), round(float(g), 9), k): v
            for w, g, k, v in frame[KEY + ["distance_squared"]].itertuples(index=False)}


def check_source_centre(perturbation: str, trial: Trial):
    """Scaling must use the same disk centre as its source run (SWD and Chamfer)."""
    if perturbation != "spatial_scaling":
        return
    path = PERTURBATION_DIR / SOURCES[perturbation] / trial.name / perturbation / "run_config.yaml"
    source = yaml.safe_load(open(path))["trial"]["ellipse_centre"]
    if list(trial.ellipse_centre) != list(source):
        raise RuntimeError(f"disk centre {trial.ellipse_centre} differs from the source run's {source}")


def check_reproduction(recorded, window_index, magnitude, estimates):
    for key in KERNELS:
        expected = recorded.get((int(window_index), round(float(magnitude), 9), key))
        if expected is None:
            raise RuntimeError(f"window {window_index}, magnitude {magnitude}, {key}: not in source run")
        ours = np.nan if estimates is None else estimates[key]["standard"]
        if np.isnan(expected) and np.isnan(ours):
            continue
        if not abs(ours - expected) <= REPRODUCTION_TOLERANCE:
            raise RuntimeError(f"window {window_index}, magnitude {magnitude}, {key}: standard "
                               f"{ours!r} differs from recorded {expected!r}")


# --- Output ---

def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


class Log:
    def __init__(self, path: Path):
        self.handle = open(path, "a", encoding="utf-8")

    def __call__(self, text: str):
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {text}"
        print(line, flush=True)
        self.handle.write(line + "\n")
        self.handle.flush()


def completed_keys(path: Path) -> set:
    """Comparisons whose three kernel rows are all on disk."""
    if not path.exists() or path.stat().st_size == 0:
        return set()
    frame = pd.read_csv(path, usecols=KEY)
    counts = frame.groupby(["window_index", frame.magnitude.round(9)]).metric.nunique()
    return {(int(w), float(g)) for (w, g), c in counts.items() if c == len(KERNELS)}


def finish_summary(results_path: Path, folder: Path):
    frame = pd.read_csv(results_path).drop_duplicates(KEY, keep="last")
    summary = summarize_distances(frame)
    summary.to_csv(folder / "summary.csv", index=False)


def write_root_summaries(run_dir: Path, perturbation: str, trials):
    for name in ESTIMATORS:
        parts = [run_dir / name / trial / perturbation / "summary.csv" for trial in trials]
        parts = [pd.read_csv(p) for p in parts if p.exists()]
        if parts:
            pd.concat(parts, ignore_index=True).to_csv(
                run_dir / name / f"{perturbation}_summary.csv", index=False)


# --- One perturbation on one trial ---

def run_one(perturbation, trial_name, run_dir, config, args, log):
    method = METHODS[perturbation]
    source_args, source_config = source_arguments(perturbation)
    trial = Trial.load(source_args.trials_dir, trial_name)
    real = Stream(trial.real_path, "real")
    try:
        if perturbation == "temporal_offset":
            source_args = TemporalOffset.resolved_args(trial, source_args)
        sweep = getattr(source_args, method.sweep_argument)
        windows = plan_windows(trial, real, source_args)
        method.validate_coverage(trial, real, windows, sweep)
        if args.max_windows:
            windows = windows.head(args.max_windows)
        check_source_centre(perturbation, trial)
        recorded = recorded_values(perturbation, trial_name)
        source_has_mmd = bool(set(KERNELS) & set(source_config["metric_settings"]))
        if source_has_mmd != bool(recorded):
            raise RuntimeError("the source run's MMD rows do not match its settings")
        if not source_has_mmd:
            log(f"{trial_name} / {perturbation}: source run has no MMD, reproduction check skipped")
        window_config = {**config, "feature_scales": source_config["feature_scales"],
                         "sensor": source_config["sensor"]}

        folders = {name: run_dir / name / trial_name / perturbation for name in ESTIMATORS}
        for name, folder in folders.items():
            folder.mkdir(parents=True, exist_ok=True)
            windows.to_csv(folder / "windows.csv", index=False)
            with open(folder / "run_config.yaml", "w") as handle:
                yaml.safe_dump({
                    "experiment": perturbation, "estimator": name, "trial": trial_name,
                    "script": "experiments/unbiased_perturbation_mmd.py",
                    "source_run": f"output/perturbation/{SOURCES[perturbation]}",
                    "rotation_period_us": trial.rotation_period_us,
                    "rotation_period_source": trial.rotation_period_source,
                    "ellipse_centre": list(trial.ellipse_centre),
                    "reproduction_check": "every comparison" if source_has_mmd else "skipped, no MMD in source run",
                    "sweep": [float(v) for v in sweep],
                    "seed": source_args.seed, "temporal_window_us": source_args.temporal_window,
                    "first_period": source_args.first_period, "periods": source_args.periods,
                    "n_windows": int(len(windows)), "max_windows": args.max_windows,
                    "feature_scales": source_config["feature_scales"],
                }, handle, sort_keys=False)

        done = (completed_keys(folders["standard"] / "results.csv")
                & completed_keys(folders["unbiased"] / "results.csv"))
        writers = {name: ResultWriter(folder / "results.csv", resume=True)
                   for name, folder in folders.items()}
        started, computed = time.time(), 0
        try:
            for row in windows.itertuples():
                window = prepare_window(row, trial, real, window_config)
                base = {"trial": trial_name, "perturbation": perturbation, "seed": source_args.seed,
                        "period_index": row.period_index, "window_index": row.window_index,
                        "window_start_us": row.window_start_us, "window_end_us": row.window_end_us}
                for magnitude in sweep:
                    if (int(row.window_index), round(float(magnitude), 9)) in done:
                        continue
                    modified = method.apply(window, magnitude,
                                            window_rng(source_args.seed, perturbation, window))
                    info = {**base, "magnitude": magnitude, method.parameter: magnitude,
                            **method.details(window, magnitude, modified)}
                    n, m = len(window.points), len(modified)
                    estimates = None
                    if min(n, m) >= MIN_EVENTS:
                        index_x, index_y = matched_pairs(method, window, magnitude, modified,
                                                         source_args.seed)
                        estimates = both_estimates(window.points, modified, index_x, index_y,
                                                   config["mmd"])
                    if source_has_mmd:
                        check_reproduction(recorded, row.window_index, magnitude, estimates)
                    for name, rows in metric_rows(info, n, m, estimates).items():
                        writers[name].extend(rows)
                    computed += 1
                for writer in writers.values():
                    writer.flush()
        finally:
            for writer in writers.values():
                writer.close()
        for name, folder in folders.items():
            finish_summary(folder / "results.csv", folder)
        log(f"{trial_name} / {perturbation}: {len(windows)} windows x {len(sweep)} magnitudes, "
            f"{computed} computed, {time.time() - started:.0f} s")
    finally:
        real.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--perturbations", nargs="+", default=ORDER, choices=ORDER)
    parser.add_argument("--trials", nargs="+", default=TRIALS)
    parser.add_argument("--max-windows", type=int, default=None, help="first N windows only (smoke test)")
    parser.add_argument("--resume", type=Path, default=None, help="continue this run folder")
    parser.add_argument("--name", default="unbiased_perturbation_mmd", help="run folder prefix")
    args = parser.parse_args()

    config = load_config()
    if args.resume:
        run_dir = args.resume
    else:
        run_dir = PERTURBATION_DIR / f"{args.name}_{datetime.now():%Y%m%d_%H%M%S}"
        run_dir.mkdir(parents=True, exist_ok=False)
        with open(run_dir / "run_config.yaml", "w") as handle:
            yaml.safe_dump({
                "experiment": "unbiased_perturbation_mmd",
                "plan": "docs/unbiased-perturbation-mmd-plan.md",
                "script": "experiments/unbiased_perturbation_mmd.py",
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "git_commit": git_commit(),
                "source_runs": {k: f"output/perturbation/{v}" for k, v in SOURCES.items()},
                "perturbations": args.perturbations, "trials": args.trials,
                "max_windows": args.max_windows,
                "kernels": {k: {"half_similarity_distance_px": d, "target_similarity": TARGET_SIMILARITY}
                            for k, d in KERNELS.items()},
                "mmd_backend": config["mmd"]["backend"], "mmd_chunk_size": config["mmd"]["chunk_size"],
                "estimators": {
                    "standard": "A/(n(n-1)) + B/(m(m-1)) - 2 * cross/(n m)  (mmd.py, unchanged)",
                    "unbiased": "same A and B; cross term over unmatched pairs: "
                                "(cross - sum of k over the p matched pairs) / (n m - p)",
                },
                "reproduction_tolerance": REPRODUCTION_TOLERANCE,
            }, handle, sort_keys=False)
    log = Log(run_dir / "log.txt")
    log(f"run folder {run_dir}")
    started = time.time()
    failures = []
    for perturbation in args.perturbations:
        for trial_name in args.trials:
            # A failed check stops this perturbation on this recording only; the run
            # moves on so one failure does not cost the rest of the night.
            try:
                run_one(perturbation, trial_name, run_dir, config, args, log)
            except Exception as error:  # noqa: BLE001 - logged and reported at the end
                failures.append(f"{trial_name} / {perturbation}: {error}")
                log(f"FAILED {trial_name} / {perturbation}: {error}\n{traceback.format_exc()}")
        write_root_summaries(run_dir, perturbation, args.trials)
    log(f"finished in {(time.time() - started) / 3600:.2f} h, "
        f"{len(failures)} failed perturbation-recording pairs")
    for failure in failures:
        log(f"  failed: {failure}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
