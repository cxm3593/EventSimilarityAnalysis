"""Real-data counterpart of the toy problem: A, B, C and MMD^2 for a few F1 windows.

For three windows of the first F1 rotation (spread over the rotation) and a few
magnitudes of translation, jitter and subsampling, it rebuilds the reference window X and
the perturbed window Y exactly as the overnight run did, and reports per kernel:

    A, B            within-window averages (each event's self-comparison left out)
    C standard      average over all m x n cross pairs
    C unbiased      average over the cross pairs that are not matched pairs
    kappa           average similarity of the matched pairs
    MMD^2           A + B - 2C under each estimator, and the distance sqrt(max(MMD^2, 0))

Notation as in the paper: X has m events, Y has n events.
The standard MMD^2 is checked against the recorded value of the source run.
Reuses experiments/unbiased_perturbation_mmd.py without changing it.

    python analysis/unbiased_mmd_data_example.py docs/unbiased-mmd-meeting
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))
from common import Stream, Trial, load_config  # noqa: E402
from event_analysis_toolbox.mmd import mmd_analysis  # noqa: E402
from perturbation_methods import METHODS  # noqa: E402
from perturbation_shared import plan_windows, prepare_window, window_rng  # noqa: E402
from unbiased_perturbation_mmd import (KERNELS, TARGET_SIMILARITY, matched_pairs,  # noqa: E402
                                       recorded_values, source_arguments)

TRIAL = "optical_chopper_data_f1"
MAGNITUDES = {
    "spatial_offset": [0.0, 1.0, 3.0, 9.0],
    "spatial_jitter": [2.0, 6.0, 16.0],
    "subsampling": [0.75, 0.5, 0.25],
}
N_WINDOWS = 3


def terms(x, y, index_x, index_y, mmd_config):
    result = mmd_analysis(
        x, y,
        kernels=[{"rbf_kernel_max_distance": d, "rbf_kernel_target_similarity": TARGET_SIMILARITY}
                 for d in KERNELS.values()],
        biased=False, backend=mmd_config["backend"], chunk_size=mmd_config["chunk_size"],
        progress=False,
    )
    m, n, p = len(x), len(y), len(index_x)
    squared_gap = np.sum((x[index_x] - y[index_y]) ** 2, axis=1)
    rows = []
    for key, kernel in zip(KERNELS, result["kernels"]):
        sums = kernel["kernel_sums"]
        matched = float(np.exp(-kernel["gamma"] * squared_gap).sum())
        a = sums["a"] / (m * (m - 1))
        b = sums["b"] / (n * (n - 1))
        c_standard = sums["cross"] / (m * n)
        c_unbiased = (sums["cross"] - matched) / (m * n - p)
        rows.append(dict(
            metric=key, m=m, n=n, matched_pairs=p, A=a, B=b,
            C_standard=c_standard, C_unbiased=c_unbiased, kappa=matched / p,
            mmd2_standard=a + b - 2 * c_standard, mmd2_unbiased=a + b - 2 * c_unbiased,
            mmd2_standard_library=kernel["mmd_squared"],
        ))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = load_config()

    rows = []
    for perturbation, magnitudes in MAGNITUDES.items():
        method = METHODS[perturbation]
        source_args, source_config = source_arguments(perturbation)
        trial = Trial.load(source_args.trials_dir, TRIAL)
        real = Stream(trial.real_path, "real")
        try:
            windows = plan_windows(trial, real, source_args)
            picks = windows.iloc[np.linspace(0, len(windows) - 1, N_WINDOWS + 2).round().astype(int)[1:-1]]
            recorded = recorded_values(perturbation, TRIAL)
            window_config = {**config, "feature_scales": source_config["feature_scales"],
                             "sensor": source_config["sensor"]}
            for row in picks.itertuples():
                window = prepare_window(row, trial, real, window_config)
                for magnitude in magnitudes:
                    modified = method.apply(window, magnitude,
                                            window_rng(source_args.seed, perturbation, window))
                    index_x, index_y = matched_pairs(method, window, magnitude, modified,
                                                     source_args.seed)
                    for values in terms(window.points, modified, index_x, index_y, config["mmd"]):
                        expected = recorded[(int(row.window_index), round(float(magnitude), 9),
                                             values["metric"])]
                        if abs(values["mmd2_standard_library"] - expected) > 1e-9:
                            raise RuntimeError(f"{perturbation} window {row.window_index} "
                                               f"{magnitude}: standard MMD^2 differs from recorded")
                        rows.append({"perturbation": perturbation, "window_index": row.window_index,
                                     "window_start_us": row.window_start_us,
                                     "magnitude": magnitude, **values})
                    print(perturbation, row.window_index, magnitude, flush=True)
        finally:
            real.close()

    frame = pd.DataFrame(rows).drop(columns="mmd2_standard_library")
    frame["distance_standard"] = np.sqrt(frame.mmd2_standard.clip(lower=0))
    frame["distance_unbiased"] = np.sqrt(frame.mmd2_unbiased.clip(lower=0))
    path = args.out_dir / "data_example_f1.csv"
    frame.to_csv(path, index=False)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
