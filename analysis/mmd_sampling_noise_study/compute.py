"""MMD sampling noise study: null MMD^2 between two random subsets of the same window.

Plan: docs/mmd-sampling-noise-study.md. For each window of the first rotation and each seed,
every case draws two subsets of the window's events, built as one shared part plus a part
only in subset 1 and a part only in subset 2. The two subsets are compared by the unbiased
perturbation MMD: shared events are the same event in both subsets, so they are matched
pairs and are left out of the cross similarity. With no shared events this is the standard
unbiased MMD. The true MMD^2 is zero in every case.

    A  mean similarity over pairs of different events of subset 1
    B  mean similarity over pairs of different events of subset 2
    C  mean similarity over subset 1 - subset 2 pairs, shared (matched) pairs left out
    MMD^2 = A + B - 2C

Windows and settings come from the subsampling source run, through
experiments/unbiased_perturbation_mmd.py, which is not changed.

    python analysis/mmd_sampling_noise_study/compute.py --trial-run     3 windows, 2 seeds
    python analysis/mmd_sampling_noise_study/compute.py --trial-run --seeds 100   3 windows, 100 seeds
    python analysis/mmd_sampling_noise_study/compute.py                 all windows, 20 seeds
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
from perturbation_shared import plan_windows, prepare_window  # noqa: E402
from unbiased_perturbation_mmd import (KERNELS, SOURCES, TARGET_SIMILARITY,  # noqa: E402
                                       git_commit, source_arguments)

SOURCE = "subsampling"  # windows and settings of this perturbation's source run
OVERNIGHT = ROOT / "output/perturbation/unbiased_perturbation_mmd_20261116_191351"
TRIAL_WINDOWS = [98, 196, 293]
SEED_BASE = 20261211
TOLERANCE = 1e-9
MIN_SEEDS_TO_JUDGE = 10
# name: (shared, only in subset 1, only in subset 2), as fractions of the window's events
CASES = {
    "10_vs_10": (0.00, 0.10, 0.10),
    "25_vs_25": (0.00, 0.25, 0.25),
    "50_vs_50": (0.00, 0.50, 0.50),
    "50_vs_50_overlap": (0.25, 0.25, 0.25),
    "75_vs_75_overlap": (0.50, 0.25, 0.25),
    "90_vs_90_overlap": (0.80, 0.10, 0.10),
}
DISJOINT = [name for name, (shared, _, _) in CASES.items() if shared == 0]


def draw_subsets(n_events, fractions, rng):
    """Indices of subset 1 and subset 2, shared events first in both, and the shared count."""
    # Rounded down, so the three parts never need more events than the window has.
    shared, only_1, only_2 = (int(np.floor(f * n_events)) for f in fractions)
    if shared + only_1 + only_2 > n_events:
        raise RuntimeError("the subsets need more events than the window has")
    order = rng.permutation(n_events)
    s = order[:shared]
    a = order[shared:shared + only_1]
    b = order[shared + only_1:shared + only_1 + only_2]
    if len(a) != only_1 or len(b) != only_2:
        raise RuntimeError("a subset did not get its requested size")
    return np.concatenate([s, a]), np.concatenate([s, b]), shared


def null_terms(x, y, shared, mmd_config):
    """A, B, C and MMD^2 per kernel; the first `shared` events of x and y are the same events."""
    result = mmd_analysis(
        x, y,
        kernels=[{"rbf_kernel_max_distance": d, "rbf_kernel_target_similarity": TARGET_SIMILARITY}
                 for d in KERNELS.values()],
        biased=False, backend=mmd_config["backend"], chunk_size=mmd_config["chunk_size"],
        progress=False,
    )
    if shared and not np.array_equal(x[:shared], y[:shared]):
        raise RuntimeError("shared events differ between the subsets")
    m, n = len(x), len(y)
    rows = []
    for metric, kernel in zip(KERNELS, result["kernels"]):
        sums = kernel["kernel_sums"]
        matched = float(shared)  # a shared event is identical in both subsets: similarity 1
        a, b = sums["a"] / (m * (m - 1)), sums["b"] / (n * (n - 1))
        c = (sums["cross"] - matched) / (m * n - shared)
        rows.append(dict(metric=metric, m=m, n=n, shared=shared, A=a, B=b, C=c,
                         mmd2=a + b - 2.0 * c, mmd2_standard=kernel["mmd_squared"]))
    return rows


def summarise(results):
    """Per case and kernel: spread over windows, and the null mean over seeds."""
    seed_means = (results.groupby(["case", "metric", "seed"]).mmd2.mean()
                  .rename("null_mean").reset_index())
    spread = results.groupby(["case", "metric"]).agg(
        windows=("window_index", "nunique"), seeds=("seed", "nunique"),
        mean_m=("m", "mean"), sd_over_windows=("mmd2", "std"),
        fraction_negative=("mmd2", lambda v: float((v < 0).mean())))
    means = seed_means.groupby(["case", "metric"]).null_mean.agg(
        average_null_mean="mean", sd_null_mean="std")
    summary = spread.join(means).reset_index()
    summary["standard_error"] = summary.sd_null_mean / np.sqrt(summary.seeds)
    summary["case_order"] = summary.case.map(list(CASES).index)
    return (summary.sort_values(["case_order", "metric"]).drop(columns="case_order")
            .reset_index(drop=True), seed_means)


def checks(results, summary):
    rows = []
    for row in summary.itertuples():
        # The standard error comes from the spread over seeds; with few seeds it is too
        # uncertain to judge, so the check is left open (None) below MIN_SEEDS_TO_JUDGE.
        limit = 3 * row.standard_error
        judged = row.seeds >= MIN_SEEDS_TO_JUDGE and np.isfinite(limit)
        rows.append(dict(check="average null mean within 3 standard errors of zero",
                         case=row.case, metric=row.metric, value=row.average_null_mean,
                         limit=limit, passed=bool(abs(row.average_null_mean) <= limit) if judged else None))
    disjoint = results[results.case.isin(DISJOINT)]
    for (case, metric), block in disjoint.groupby(["case", "metric"]):
        difference = float((block.mmd2 - block.mmd2_standard).abs().max())
        rows.append(dict(check="disjoint case equals the standard unbiased MMD of src/",
                         case=case, metric=metric, value=difference, limit=TOLERANCE,
                         passed=difference <= TOLERANCE))
    return pd.DataFrame(rows)


def subsampling_reference(trial):
    """Spread over windows of the overnight subsampling run (full window against a subset)."""
    path = OVERNIGHT / "unbiased" / trial / "subsampling" / "results.csv"
    frame = pd.read_csv(path, usecols=["window_index", "magnitude", "metric", "n_events_a",
                                       "n_events_b", "distance_squared"])
    frame = frame[frame.magnitude < 1]
    return frame.groupby(["magnitude", "metric"]).agg(
        windows=("window_index", "nunique"), mean_m=("n_events_a", "mean"),
        mean_n=("n_events_b", "mean"), sd_over_windows=("distance_squared", "std"),
        mean_mmd2=("distance_squared", "mean"),
        fraction_negative=("distance_squared", lambda v: float((v < 0).mean()))).reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trial", default="optical_chopper_data_f1")
    parser.add_argument("--seeds", type=int, default=None, help="default 20, or 2 with --trial-run")
    parser.add_argument("--trial-run", action="store_true", help="3 windows")
    args = parser.parse_args()
    seeds = args.seeds or (2 if args.trial_run else 20)
    config = load_config()
    started = datetime.now()
    label = f"trial_{started:%Y%m%d_%H%M%S}" if args.trial_run else f"{started:%Y%m%d_%H%M%S}"
    run_dir = ROOT / "output/mmd_sampling_noise_study" / label
    run_dir.mkdir(parents=True, exist_ok=True)

    source_args, source_config = source_arguments(SOURCE)
    trial = Trial.load(source_args.trials_dir, args.trial)
    real = Stream(trial.real_path, "real")
    rows, begin = [], time.time()
    try:
        windows = plan_windows(trial, real, source_args)
        if args.trial_run:
            windows = windows[windows.window_index.isin(TRIAL_WINDOWS)]
        window_config = {**config, "feature_scales": source_config["feature_scales"],
                         "sensor": source_config["sensor"]}
        for count, row in enumerate(windows.itertuples(), 1):
            points = prepare_window(row, trial, real, window_config).points
            for seed in range(seeds):
                for case_id, (case, fractions) in enumerate(CASES.items()):
                    rng = np.random.default_rng([SEED_BASE, seed, int(row.window_index), case_id])
                    index_1, index_2, shared = draw_subsets(len(points), fractions, rng)
                    for values in null_terms(points[index_1], points[index_2], shared, config["mmd"]):
                        rows.append({"window_index": row.window_index, "n_window": len(points),
                                     "seed": seed, "case": case, **values})
            if count % 20 == 0 or count == len(windows):
                print(f"{count}/{len(windows)} windows, {time.time() - begin:.0f} s", flush=True)
    finally:
        real.close()

    results = pd.DataFrame(rows)
    if not np.isfinite(results.mmd2).all():
        raise RuntimeError("non-finite MMD^2")
    results.to_csv(run_dir / "results.csv", index=False)
    summary, seed_means = summarise(results)
    summary.to_csv(run_dir / "summary.csv", index=False)
    seed_means.to_csv(run_dir / "null_means.csv", index=False)
    check = checks(results, summary)
    check.to_csv(run_dir / "check.csv", index=False)
    subsampling_reference(args.trial).to_csv(run_dir / "subsampling_reference.csv", index=False)

    with open(run_dir / "run_config.yaml", "w") as handle:
        yaml.safe_dump({
            "study": "mmd_sampling_noise_study", "plan": "docs/mmd-sampling-noise-study.md",
            "script": "analysis/mmd_sampling_noise_study/compute.py",
            "trial": args.trial, "trial_run": args.trial_run,
            "source_run": f"output/perturbation/{SOURCES[SOURCE]}",
            "rotation_period_us": trial.rotation_period_us,
            "rotation_period_source": trial.rotation_period_source,
            "temporal_window_us": source_args.temporal_window,
            "feature_scales": source_config["feature_scales"],
            "kernels_px": dict(KERNELS), "kernel_target_similarity": TARGET_SIMILARITY,
            "estimator": "unbiased perturbation MMD, shared events as matched pairs (similarity 1)",
            "cases": {name: dict(shared=s, only_in_subset_1=a, only_in_subset_2=b)
                      for name, (s, a, b) in CASES.items()},
            "seeds": seeds, "seed_base": SEED_BASE, "windows": int(len(windows)),
            "started": started.isoformat(timespec="seconds"), "seconds": round(time.time() - begin),
            "git_commit": git_commit(),
        }, handle, sort_keys=False)

    pd.set_option("display.width", 220)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(check.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(f"Run folder: {run_dir}")
    failed = check[check.passed == False]  # noqa: E712  (None = not enough seeds to judge)
    if len(failed):
        sys.exit("CHECK FAILED")


if __name__ == "__main__":
    main()
