"""MMD kernel jitter study: A, B, C and the MMD distance for many kernel sizes.

Plan: docs/mmd-kernel-jitter-study.md. For each window of the first rotation of F1 and each
jitter range, the window is jittered exactly as in the overnight run and compared with the
original window by the unbiased perturbation MMD, for 15 kernel sizes:

    A  reference similarity   mean over pairs of different events of the reference window
    B  perturbed similarity   mean over pairs of different events of the perturbed window
    C  cross similarity       mean over reference-perturbed pairs, matched pairs left out
    MMD^2 = A + B - 2C

Windows, jitter seed and settings come from the source run of the overnight run, through
experiments/unbiased_perturbation_mmd.py, which is not changed. Where the overnight run has
the same jitter range and kernel, its MMD^2 (standard and unbiased) must be reproduced.

    python analysis/mmd_kernel_jitter_study/compute.py --test 1
    python analysis/mmd_kernel_jitter_study/compute.py --test 2 --run-dir <folder of test 1>
    python analysis/mmd_kernel_jitter_study/compute.py --test trial
    python analysis/mmd_kernel_jitter_study/compute.py --perturbation spatial_offset --magnitudes 1 3 9 25 --window-step 4

With --perturbation other than spatial_jitter, the column jitter_px holds that perturbation's
magnitude (offset in px per axis, or scale factor).
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))
from common import Stream, Trial, load_config  # noqa: E402
from event_analysis_toolbox.mmd import mmd_analysis  # noqa: E402
from perturbation_methods import METHODS  # noqa: E402
from perturbation_shared import plan_windows, prepare_window, window_rng  # noqa: E402
from unbiased_perturbation_mmd import (SOURCES, TARGET_SIMILARITY, git_commit,  # noqa: E402
                                       matched_pairs, source_arguments)

TRIAL = "optical_chopper_data_f1"
PERTURBATION = "spatial_jitter"
KERNEL_SIZES = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300]
TESTS = {"1": [16.0], "2": [2.0, 8.0, 32.0, 64.0, 128.0], "trial": [2.0, 8.0, 16.0, 128.0]}
TRIAL_WINDOWS = [98, 196, 293]
OVERNIGHT = ROOT / "output/perturbation/unbiased_perturbation_mmd_20261116_191351"
# Scaling with the corrected disk centre (docs/known-issues.md, issue 2)
SCALING_MMD_RUN = ROOT / "output/perturbation/unbiased_perturbation_mmd_scaling_20261223_193447"
TOLERANCE = 1e-9
KEYS = ["jitter_px", "kernel_px"]


def terms(x, y, index_x, index_y, mmd_config):
    result = mmd_analysis(
        x, y,
        kernels=[{"rbf_kernel_max_distance": d, "rbf_kernel_target_similarity": TARGET_SIMILARITY}
                 for d in KERNEL_SIZES],
        biased=False, backend=mmd_config["backend"], chunk_size=mmd_config["chunk_size"],
        progress=False,
    )
    m, n, p = len(x), len(y), len(index_x)  # paper notation: X has m events, Y has n
    gap = np.sum((x[index_x] - y[index_y]) ** 2, axis=1)
    rows = []
    for d, kernel in zip(KERNEL_SIZES, result["kernels"]):
        sums = kernel["kernel_sums"]
        matched = float(np.exp(-kernel["gamma"] * gap).sum())
        a, b = sums["a"] / (m * (m - 1)), sums["b"] / (n * (n - 1))
        c = (sums["cross"] - matched) / (m * n - p)
        mmd2 = a + b - 2.0 * c
        rows.append(dict(kernel_px=d, m=m, n=n, A=a, B=b, C=c, matched_mean_kernel=matched / p,
                         mmd2=mmd2, distance=float(np.sqrt(max(mmd2, 0.0))),
                         mmd2_standard=kernel["mmd_squared"]))
    return rows


def reference_run(perturbation):
    return SCALING_MMD_RUN if perturbation == "spatial_scaling" else OVERNIGHT


def recorded(estimator, perturbation=PERTURBATION):
    path = reference_run(perturbation) / estimator / TRIAL / perturbation / "results.csv"
    frame = pd.read_csv(path, usecols=["window_index", "magnitude", "metric", "distance_squared"])
    frame["kernel_px"] = frame.metric.str.extract(r"mmd_rbf(\d+)", expand=False).astype(int)
    return frame.rename(columns={"magnitude": "jitter_px", "distance_squared": f"recorded_{estimator}"}
                        ).drop(columns="metric")


def check_against_overnight(results, perturbation=PERTURBATION):
    keys = ["window_index"] + KEYS
    merged = results
    for estimator in ("unbiased", "standard"):
        merged = merged.merge(recorded(estimator, perturbation), on=keys, how="left")
    merged = merged.dropna(subset=["recorded_unbiased"])
    merged["difference_unbiased"] = (merged.mmd2 - merged.recorded_unbiased).abs()
    merged["difference_standard"] = (merged.mmd2_standard - merged.recorded_standard).abs()
    check = merged.groupby(KEYS).agg(
        windows=("window_index", "nunique"), max_difference_unbiased=("difference_unbiased", "max"),
        max_difference_standard=("difference_standard", "max")).reset_index()
    check["passed"] = (check[["max_difference_unbiased", "max_difference_standard"]] <= TOLERANCE).all(axis=1)
    return check


def summarise(results):
    grouped = results.groupby(KEYS)
    summary = grouped.agg(
        windows=("window_index", "nunique"), median_distance=("distance", "median"),
        q05_distance=("distance", lambda v: v.quantile(0.05)),
        q95_distance=("distance", lambda v: v.quantile(0.95)),
        median_mmd2=("mmd2", "median"), mean_mmd2=("mmd2", "mean"),
        median_A=("A", "median"), median_B=("B", "median"), median_C=("C", "median"),
    ).reset_index()
    best = summary.loc[summary.groupby("jitter_px").median_distance.idxmax(),
                       ["jitter_px", "kernel_px", "median_distance"]]
    best = best.rename(columns={"kernel_px": "matching_kernel_px"})
    best["at_edge_of_list"] = best.matching_kernel_px.isin([KERNEL_SIZES[0], KERNEL_SIZES[-1]])
    return summary, best


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--test", choices=list(TESTS), default=None)
    parser.add_argument("--run-dir", type=Path, default=None, help="add to this run")
    parser.add_argument("--perturbation", default=PERTURBATION,
                        choices=["spatial_jitter", "spatial_offset", "spatial_scaling"])
    parser.add_argument("--magnitudes", type=float, nargs="+", default=None,
                        help="overrides the test's jitter ranges")
    parser.add_argument("--window-step", type=int, default=1, help="use every k-th window")
    args = parser.parse_args()
    if args.test is None and args.magnitudes is None:
        parser.error("give --test or --magnitudes")
    perturbation = args.perturbation
    magnitudes = args.magnitudes or TESTS[args.test]
    label = args.test or "custom"
    config = load_config()
    started = datetime.now()
    prefix = "trial_" if args.test == "trial" else ("" if perturbation == PERTURBATION else f"{perturbation}_")
    run_dir = args.run_dir or (ROOT / "output/mmd_kernel_jitter_study" / f"{prefix}{started:%Y%m%d_%H%M%S}")
    run_dir.mkdir(parents=True, exist_ok=True)

    method = METHODS[perturbation]
    source_args, source_config = source_arguments(perturbation)
    trial = Trial.load(source_args.trials_dir, TRIAL)
    real = Stream(trial.real_path, "real")
    rows, begin = [], time.time()
    try:
        windows = plan_windows(trial, real, source_args)
        if args.test == "trial":
            windows = windows[windows.window_index.isin(TRIAL_WINDOWS)]
        windows = windows.iloc[::args.window_step]
        window_config = {**config, "feature_scales": source_config["feature_scales"],
                         "sensor": source_config["sensor"]}
        for count, row in enumerate(windows.itertuples(), 1):
            window = prepare_window(row, trial, real, window_config)
            for jitter in magnitudes:
                modified = method.apply(window, jitter, window_rng(source_args.seed, perturbation, window))
                index_x, index_y = matched_pairs(method, window, jitter, modified, source_args.seed)
                for values in terms(window.points, modified, index_x, index_y, config["mmd"]):
                    rows.append({"window_index": row.window_index,
                                 "window_start_us": row.window_start_us, "jitter_px": jitter, **values})
            if count % 50 == 0 or count == len(windows):
                print(f"{count}/{len(windows)} windows, {time.time() - begin:.0f} s", flush=True)
    finally:
        real.close()

    results = pd.DataFrame(rows)
    path = run_dir / "results.csv"
    if path.exists():  # a later test adds its jitter ranges to the same run
        earlier = pd.read_csv(path)
        results = pd.concat([earlier[~earlier.jitter_px.isin(magnitudes)], results], ignore_index=True)
    if not np.isfinite(results.mmd2).all():
        raise RuntimeError("non-finite MMD^2")
    results.to_csv(path, index=False)
    summary, best = summarise(results)
    summary.to_csv(run_dir / "summary.csv", index=False)
    best.to_csv(run_dir / "matching_kernel_size.csv", index=False)
    check = check_against_overnight(results, perturbation)
    check.to_csv(run_dir / "check.csv", index=False)

    config_path = run_dir / "run_config.yaml"
    record = yaml.safe_load(open(config_path)) if config_path.exists() else {
        "study": "mmd_kernel_jitter_study", "plan": "docs/mmd-kernel-jitter-study.md",
        "script": "analysis/mmd_kernel_jitter_study/compute.py",
        "trial": TRIAL, "perturbation": perturbation,
        "magnitude_column": "jitter_px holds the perturbation magnitude",
        "source_run": f"output/perturbation/{SOURCES[perturbation]}",
        "checked_against": str(reference_run(perturbation).relative_to(ROOT).as_posix()),
        "rotation_period_us": trial.rotation_period_us,
        "rotation_period_source": trial.rotation_period_source,
        "seed": source_args.seed, "temporal_window_us": source_args.temporal_window,
        "feature_scales": source_config["feature_scales"],
        "kernel_sizes_px": KERNEL_SIZES, "kernel_target_similarity": TARGET_SIMILARITY,
        "estimator": "unbiased perturbation MMD (matched pairs left out of C)", "tests": {},
    }
    record["tests"][label] = {
        "jitter_ranges_px": magnitudes, "window_step": args.window_step, "windows": int(len(windows)),
        "started": started.isoformat(timespec="seconds"), "seconds": round(time.time() - begin),
        "git_commit": git_commit()}
    with open(config_path, "w") as handle:
        yaml.safe_dump(record, handle, sort_keys=False)

    print(check.to_string(index=False))
    print(best.to_string(index=False))
    print(f"Run folder: {run_dir}")
    if not check.passed.all():
        sys.exit("CHECK FAILED: the overnight run was not reproduced")


if __name__ == "__main__":
    main()
