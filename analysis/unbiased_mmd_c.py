"""Check the MMD matched-pair offset on F1 subsampling, and the corrected cross term.

In the subsampling test the modified window Y is a subset of the reference window X,
so every event of Y also appears in X. The standard unbiased estimator averages the
cross term C over all n*m pairs, which includes the m pairs of an event with its own
copy (kernel value 1). Under independence no such pairs exist. Here they push the
estimate below zero by about 2(1 - K)/m, where K is the mean kernel value between
distinct events.

The corrected estimator leaves those m matched pairs out of C:

    C_corrected = (cross_sum - sum_i k(x_match(i), y_i)) / (n*m - m)

A and B are unchanged. Under subsampling, Y has the same distribution as X, so the
corrected estimate should centre on zero, with about half the windows negative.

Read-only: reuses the existing windows, seeds and MMD code without changing them, and
first checks that the standard estimate reproduces the recorded distance_squared.
Writes to output/perturbation/checks/unbiased_mmd_c/<run_id>/.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))
from common import MIN_EVENTS, Stream, Trial, load_config  # noqa: E402
from perturbation_methods import Subsampling  # noqa: E402
from perturbation_shared import plan_windows, prepare_window, window_rng  # noqa: E402
from event_analysis_toolbox.mmd import mmd_analysis  # noqa: E402

TRIALS = ROOT.parent / "EventCamCalib/output/trials"
SOURCE_RUN = ROOT / "output/perturbation/sampling_noise_20260921_210141_079777"
OUTPUT = ROOT / "output/perturbation/checks/unbiased_mmd_c"
KERNELS = {"mmd_rbf03": 3, "mmd_rbf15": 15, "mmd_rbf75": 75}
TARGET_SIMILARITY = 0.5


def subsample_indices(window, fraction: float, seed: int) -> np.ndarray:
    """The reference indices kept by Subsampling.apply, drawn with the same generator."""
    rng = window_rng(seed, Subsampling.name, window)
    count = int(round(fraction * len(window.points)))
    return np.sort(rng.permutation(len(window.points))[:count])


def corrected_mmd2(x: np.ndarray, y: np.ndarray, match: np.ndarray, mmd_settings: dict) -> list[dict]:
    """Standard and matched-pair-corrected unbiased MMD^2 for each kernel.

    match[i] is the index in x of the event that y[i] was copied from.
    """
    result = mmd_analysis(
        x, y,
        kernels=[{"rbf_kernel_max_distance": d, "rbf_kernel_target_similarity": TARGET_SIMILARITY}
                 for d in KERNELS.values()],
        biased=False,
        backend=mmd_settings["backend"],
        chunk_size=mmd_settings["chunk_size"],
        progress=False,
    )
    n, m = len(x), len(y)
    squared_gap = np.sum((x[match] - y) ** 2, axis=1)
    rows = []
    for key, kernel in zip(KERNELS, result["kernels"]):
        sums = kernel["kernel_sums"]
        matched_sum = float(np.exp(-kernel["gamma"] * squared_gap).sum())
        a_term = sums["a"] / (n * (n - 1))
        b_term = sums["b"] / (m * (m - 1))
        c_standard = sums["cross"] / (n * m)
        c_corrected = (sums["cross"] - matched_sum) / (n * m - m)
        rows.append({
            "metric": key,
            "n_events_a": n,
            "n_events_b": m,
            "mmd2_standard": kernel["mmd_squared"],
            "mmd2_corrected": a_term + b_term - 2.0 * c_corrected,
            "c_standard": c_standard,
            "c_corrected": c_corrected,
            "matched_mean_kernel": matched_sum / m,
        })
    return rows


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Per fraction and kernel: centre, spread and sign of both estimates."""
    def q(p):
        return lambda s: s.quantile(p)

    grouped = results.groupby(["retained_fraction", "metric"], sort=False)
    summary = grouped.agg(
        n_windows=("mmd2_standard", "size"),
        mean_n_events_b=("n_events_b", "mean"),
        standard_mean=("mmd2_standard", "mean"),
        standard_median=("mmd2_standard", "median"),
        standard_frac_negative=("mmd2_standard", lambda s: float((s < 0).mean())),
        corrected_mean=("mmd2_corrected", "mean"),
        corrected_median=("mmd2_corrected", "median"),
        corrected_q05=("mmd2_corrected", q(0.05)),
        corrected_q95=("mmd2_corrected", q(0.95)),
        corrected_frac_negative=("mmd2_corrected", lambda s: float((s < 0).mean())),
        predicted_offset_mean=("predicted_offset", "mean"),
        observed_offset_mean=("observed_offset", "mean"),
        recorded_abs_diff_max=("recorded_abs_diff", "max"),
    ).reset_index()
    # Standard error of the corrected mean across windows, to judge "centres on zero".
    sem = grouped["mmd2_corrected"].agg(lambda s: s.std(ddof=1) / np.sqrt(len(s))).values
    summary["corrected_mean_sem"] = sem
    summary["corrected_mean_over_sem"] = summary.corrected_mean / summary.corrected_mean_sem
    # Distances as the paper reports them: sqrt(max(MMD^2, 0)), median over windows.
    for name in ("standard", "corrected"):
        clamped = np.sqrt(np.maximum(results[f"mmd2_{name}"], 0.0))
        summary[f"{name}_median_distance"] = (clamped.groupby(
            [results.retained_fraction, results.metric], sort=False).median().values)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trial", default="optical_chopper_data_f1")
    parser.add_argument("--max-windows", type=int, default=None, help="limit for a quick test")
    args = parser.parse_args()

    source_config = yaml.safe_load(open(SOURCE_RUN / "run_config.yaml"))
    run_args = source_config["arguments"]
    sweep = run_args["subsampling_sweep"]
    seed = run_args["seed"]
    config = load_config()
    config["feature_scales"] = source_config["feature_scales"]
    config["sensor"] = source_config["sensor"]

    recorded = pd.read_csv(SOURCE_RUN / args.trial / "subsampling" / "results.csv")
    recorded = recorded[recorded.metric.isin(KERNELS)].set_index(
        ["window_index", "retained_fraction", "metric"])["distance_squared"]

    trial = Trial.load(TRIALS, args.trial)
    real = Stream(trial.real_path, "real")
    window_args = SimpleNamespace(first_period=run_args["first_period"], periods=run_args["periods"],
                                  temporal_window=run_args["temporal_window"])
    windows = plan_windows(trial, real, window_args)
    windows = windows[windows.eligible]
    if args.max_windows:
        windows = windows.head(args.max_windows)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = OUTPUT / args.trial / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    with open(out_dir / "run_config.yaml", "w") as handle:
        yaml.safe_dump({
            "script": "analysis/unbiased_mmd_c.py",
            "created_at": datetime.now().isoformat(),
            "trial": args.trial,
            "source_run": str(SOURCE_RUN.relative_to(ROOT)),
            "rotation_period_us": trial.rotation_period_us,
            "rotation_period_source": trial.rotation_period_source,
            "first_period": run_args["first_period"],
            "periods": run_args["periods"],
            "temporal_window_us": run_args["temporal_window"],
            "n_windows": int(len(windows)),
            "subsampling_sweep": sweep,
            "seed": seed,
            "feature_scales": config["feature_scales"],
            "kernels": {k: {"half_similarity_distance_px": d, "target_similarity": TARGET_SIMILARITY}
                        for k, d in KERNELS.items()},
            "mmd_backend": config["mmd"]["backend"],
            "mmd_chunk_size": config["mmd"]["chunk_size"],
            "standard_estimator": "A/(n(n-1)) + B/(m(m-1)) - 2 * cross/(n m)  (mmd.py, unchanged)",
            "corrected_estimator": "same A and B; cross term omits the m matched pairs: "
                                   "(cross - sum_i k(x_match(i), y_i)) / (n m - m)",
        }, handle, sort_keys=False)

    rows = []
    started = time.time()
    for count, row in enumerate(windows.itertuples(), 1):
        window = prepare_window(row, trial, real, config)
        if len(window.points) < MIN_EVENTS:
            continue
        for fraction in sweep:
            match = subsample_indices(window, fraction, seed)
            modified = Subsampling.apply(window, fraction, window_rng(seed, Subsampling.name, window))
            if not np.array_equal(window.points[match], modified):
                raise RuntimeError(f"window {row.window_index}: indices do not reproduce Subsampling.apply")
            for result in corrected_mmd2(window.points, modified, match, config["mmd"]):
                key = (row.window_index, fraction, result["metric"])
                rows.append({"window_index": row.window_index, "retained_fraction": fraction,
                             **result, "recorded_distance_squared": recorded.get(key, np.nan)})
        if count % 50 == 0:
            print(f"{count}/{len(windows)} windows, {time.time() - started:.0f} s", flush=True)
    real.close()

    results = pd.DataFrame(rows)
    results["recorded_abs_diff"] = (results.mmd2_standard - results.recorded_distance_squared).abs()
    results["observed_offset"] = results.mmd2_standard - results.mmd2_corrected
    # Offset from the derivation: the m matched pairs are 1/n of the n*m cross pairs, so
    # C_standard = C_corrected + (kappa - C_corrected)/n and the offset is
    # -2 (kappa - C_corrected) / n, with kappa the mean matched kernel value (1 here).
    results["predicted_offset"] = (-2.0 * (results.matched_mean_kernel - results.c_corrected)
                                   / results.n_events_a)
    results.to_csv(out_dir / "results.csv", index=False)
    summary = summarize(results)
    summary.to_csv(out_dir / "summary.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3g}".format):
        report = [
            f"{args.trial}: {results.window_index.nunique()} windows, {time.time() - started:.0f} s",
            f"max |standard - recorded distance_squared| = {results.recorded_abs_diff.max():.3g}",
            "",
            "MMD^2 x 1e-6 (signed, unclamped):",
            (summary.set_index(["retained_fraction", "metric"])[
                ["mean_n_events_b", "standard_mean", "standard_frac_negative", "corrected_mean",
                 "corrected_mean_over_sem", "corrected_median", "corrected_frac_negative"]]
             .assign(**{c: lambda s, c=c: s[c] * 1e6 for c in
                        ["standard_mean", "corrected_mean", "corrected_median"]})).to_string(),
            "",
            "Median distance over windows, sqrt(max(MMD^2, 0)):",
            summary.set_index(["retained_fraction", "metric"])[
                ["standard_median_distance", "corrected_median_distance"]].to_string(),
        ]
    text = "\n".join(report)
    print(text)
    (out_dir / "output.txt").write_text(text + "\n", encoding="utf-8")
    print(f"\nWrote {out_dir}")


if __name__ == "__main__":
    main()
