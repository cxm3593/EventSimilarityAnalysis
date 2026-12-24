"""Mean versus median over windows, for the unbiased perturbation MMD.

Each window has one signed MMD^2 estimate (column distance_squared in results.csv).
This script summarises those estimates over windows in two ways and compares them:

- median: the median over windows of the per-window distance sqrt(max(MMD^2, 0)),
  the value the paper plots now. (Up to the averaging of the two middle windows when
  the count is even, this is sqrt(max(median of MMD^2, 0)).)
- mean:   the mean over windows of the signed MMD^2, negative values kept, then
  sqrt(max(., 0)). This is the summary for which the unbiased estimator guarantees
  a correct average.

Both are on the same distance scale, so the curves can be compared directly.
Before comparing, the medians and means are checked against the run's summary.csv.

Outputs, in <run>/mean_vs_median/:
    comparison.csv          one row per (perturbation, kernel, recording, magnitude)
    comparison_summary.csv  one row per (perturbation, kernel): size of the differences
    mean_vs_median.html     6 perturbations x (RBF-3 median | mean | RBF-15 ... ), plotly
    mean_vs_median.png      the same figure, matplotlib
    run_config.yaml

    python analysis/unbiased_perturbation_mmd_mean_vs_median.py output/perturbation/unbiased_perturbation_mmd_<run_id>
"""

import argparse
import sys
from datetime import datetime
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import yaml
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.unbiased_perturbation_mmd_figures import mmd_run  # noqa: E402

FREQUENCIES = ["F1", "F2", "F3", "F4", "F5"]
FREQUENCY_COLOURS = {
    "F1": "#d1352b", "F2": "#e07b28", "F3": "#2f9e44",
    "F4": "#1f6fb4", "F5": "#7b3ea1",
}
KERNELS = ["mmd_rbf03", "mmd_rbf15", "mmd_rbf75"]
KERNEL_LABELS = {"mmd_rbf03": "RBF-3", "mmd_rbf15": "RBF-15", "mmd_rbf75": "RBF-75"}
PERTURBATIONS = [
    "spatial_offset", "spatial_scaling", "spatial_jitter",
    "subsampling", "uniform_noise", "temporal_offset",
]
PERTURBATION_LABELS = {
    "spatial_offset": "Translation (px per axis)",
    "spatial_scaling": "Scaling (factor)",
    "spatial_jitter": "Max jitter per axis (px)",
    "subsampling": "Retained fraction",
    "uniform_noise": "Added/original events",
    "temporal_offset": "Phase offset (degrees)",
}
TRIALS = [f"optical_chopper_data_f{i}" for i in range(1, 6)]
SUMMARIES = ["median", "mean"]
CHECK_TOLERANCE = 1e-9


def distance(mmd2):
    return np.sqrt(np.maximum(mmd2, 0.0))


def load_windows(run_dir: Path) -> pd.DataFrame:
    """Per-window signed MMD^2 of the unbiased estimator, all recordings and perturbations."""
    blocks = []
    for trial, perturbation in product(TRIALS, PERTURBATIONS):
        path = mmd_run(run_dir, perturbation) / "unbiased" / trial / perturbation / "results.csv"
        block = pd.read_csv(path, usecols=["trial", "perturbation", "window_index", "period_index",
                                           "magnitude", "metric", "distance", "distance_squared", "status"])
        if (block.status != "ok").any():
            raise ValueError(f"Windows with status other than ok in {path}")
        blocks.append(block)
    windows = pd.concat(blocks, ignore_index=True)
    windows["frequency"] = windows.trial.str.extract(r"_f([1-5])$", expand=False).map(lambda n: f"F{n}")
    return windows


def compare(windows: pd.DataFrame) -> pd.DataFrame:
    keys = ["perturbation", "metric", "frequency", "trial", "magnitude"]
    grouped = windows.groupby(keys).distance_squared
    table = pd.DataFrame({
        "n_windows": grouped.size(),
        "median_distance": windows.groupby(keys).distance.median(),
        "median_mmd2": grouped.median(),
        "mean_mmd2": grouped.mean(),
        "fraction_negative": grouped.apply(lambda v: float((v < 0).mean())),
    }).reset_index()
    table["mean_distance"] = distance(table.mean_mmd2)
    table["difference"] = table.mean_distance - table.median_distance
    table["relative_difference"] = np.where(table.median_distance > 0,
                                            table.difference / table.median_distance, np.nan)
    # A kernel "responds" when the summary distance is above zero.
    table["median_responds"] = table.median_distance > 0
    table["mean_responds"] = table.mean_distance > 0
    table["response_differs"] = table.median_responds != table.mean_responds
    return table


def check_against_summary(table: pd.DataFrame, run_dir: Path) -> float:
    """Largest difference to the run's own summary.csv (median distance, mean MMD^2)."""
    blocks = [pd.read_csv(mmd_run(run_dir, p) / "unbiased" / t / p / "summary.csv") for t, p in product(TRIALS, PERTURBATIONS)]
    summary = pd.concat(blocks, ignore_index=True)
    merged = table.merge(summary, on=["trial", "perturbation", "metric", "magnitude"], how="outer",
                         validate="one_to_one", indicator=True)
    if (merged._merge != "both").any():
        raise ValueError("Conditions in results.csv and summary.csv do not match.")
    worst = max((merged.median_distance_x - merged.median_distance_y).abs().max(),
                (merged.mean_mmd2 - merged.mean_distance_squared).abs().max())
    if worst > CHECK_TOLERANCE:
        raise ValueError(f"Recomputed summaries differ from summary.csv by {worst:.3g}")
    return float(worst)


def summarise(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (perturbation, metric), block in table.groupby(["perturbation", "metric"], sort=False):
        responding = block[block.median_distance > 0]
        rows.append({
            "perturbation": perturbation,
            "metric": metric,
            "n_conditions": len(block),
            "n_median_above_zero": len(responding),
            "median_relative_difference": responding.relative_difference.median(),
            "largest_relative_difference": responding.relative_difference.abs().max(),
            "largest_absolute_difference": block.difference.abs().max(),
            "n_response_differs": int(block.response_differs.sum()),
            "n_mean_above_zero_median_zero": int((block.mean_responds & ~block.median_responds).sum()),
            "n_median_above_zero_mean_zero": int((block.median_responds & ~block.mean_responds).sum()),
        })
    order = {p: i for i, p in enumerate(PERTURBATIONS)}
    return (pd.DataFrame(rows)
            .sort_values(["perturbation", "metric"], key=lambda s: s.map(order) if s.name == "perturbation" else s)
            .reset_index(drop=True))


def columns():
    """(kernel, summary) per figure column: RBF-3 median, RBF-3 mean, RBF-15 median, ..."""
    return [(kernel, summary) for kernel in KERNELS for summary in SUMMARIES]


def plotly_figure(table: pd.DataFrame) -> go.Figure:
    titles = [f"{KERNEL_LABELS[k]} {s}" for k, s in columns()]
    figure = make_subplots(rows=len(PERTURBATIONS), cols=len(titles), column_titles=titles,
                           horizontal_spacing=0.035, vertical_spacing=0.05)
    for row, perturbation in enumerate(PERTURBATIONS, 1):
        for col, (kernel, summary) in enumerate(columns(), 1):
            block = table[(table.perturbation == perturbation) & (table.metric == kernel)]
            for frequency in FREQUENCIES:
                line = block[block.frequency == frequency].sort_values("magnitude")
                figure.add_trace(go.Scatter(
                    x=line.magnitude, y=line[f"{summary}_distance"], mode="lines+markers",
                    line=dict(color=FREQUENCY_COLOURS[frequency], width=2), marker=dict(size=4),
                    name=frequency, legendgroup=frequency, showlegend=(row == 1 and col == 1),
                    customdata=np.stack([line.median_distance, line.mean_distance,
                                         line.fraction_negative], axis=-1),
                    hovertemplate=(f"{frequency}<br>%{{x}}<br>Median distance: %{{customdata[0]:.5g}}"
                                   "<br>Mean distance: %{customdata[1]:.5g}"
                                   "<br>Windows with MMD² < 0: %{customdata[2]:.0%}<extra></extra>"),
                ), row=row, col=col)
            figure.update_xaxes(title_text=PERTURBATION_LABELS[perturbation], title_font_size=10,
                                row=row, col=col)
            if summary == "mean":
                # Same y-range as the median panel beside it.
                index = (row - 1) * len(titles) + col - 1
                figure.update_yaxes(matches="y" if index == 1 else f"y{index}", row=row, col=col)
        figure.update_yaxes(title_text="MMD distance", row=row, col=1)
    figure.update_layout(
        width=1500, height=1500, template="plotly_white",
        title="Unbiased perturbation MMD: median vs mean over windows "
              "(median of per-window distances; √max(mean of signed MMD², 0))",
    )
    return figure


def matplotlib_figure(table: pd.DataFrame, path: Path) -> None:
    cols = columns()
    fig, axes = plt.subplots(len(PERTURBATIONS), len(cols), figsize=(18, 17), squeeze=False)
    for row, perturbation in enumerate(PERTURBATIONS):
        for col, (kernel, summary) in enumerate(cols):
            ax = axes[row, col]
            block = table[(table.perturbation == perturbation) & (table.metric == kernel)]
            for frequency in FREQUENCIES:
                line = block[block.frequency == frequency].sort_values("magnitude")
                ax.plot(line.magnitude, line[f"{summary}_distance"], "-o", ms=2.5, lw=1.4,
                        color=FREQUENCY_COLOURS[frequency], label=frequency)
            top = block[["median_distance", "mean_distance"]].to_numpy().max()
            ax.set_ylim(-0.03 * top, 1.08 * top if top > 0 else 1)
            ax.grid(alpha=0.3, lw=0.5)
            ax.tick_params(labelsize=7)
            ax.set_xlabel(PERTURBATION_LABELS[perturbation], fontsize=8)
            if row == 0:
                ax.set_title(f"{KERNEL_LABELS[kernel]} {summary}", fontsize=11, fontweight="bold")
            if col == 0:
                ax.set_ylabel("MMD distance", fontsize=8)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Unbiased perturbation MMD: median vs mean over windows\n"
                 "median: of the per-window distances √max(MMD², 0); mean: of the signed MMD², then √max(·, 0); "
                 "y-range shared within each kernel", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="an unbiased_perturbation_mmd_<run_id> folder")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    out_dir = run_dir / "mean_vs_median"
    out_dir.mkdir(exist_ok=True)

    windows = load_windows(run_dir)
    table = compare(windows)
    worst = check_against_summary(table, run_dir)
    print(f"Check against summary.csv passed, largest difference {worst:.3g}")
    summary = summarise(table)

    table.to_csv(out_dir / "comparison.csv", index=False)
    summary.to_csv(out_dir / "comparison_summary.csv", index=False)
    plotly_figure(table).write_html(out_dir / "mean_vs_median.html", include_plotlyjs=True)
    matplotlib_figure(table, out_dir / "mean_vs_median.png")
    with open(out_dir / "run_config.yaml", "w") as handle:
        yaml.safe_dump({
            "script": "analysis/unbiased_perturbation_mmd_mean_vs_median.py",
            "created": datetime.now().isoformat(timespec="seconds"),
            "source_run": str(run_dir),
            "estimator": "unbiased perturbation MMD (run's unbiased/ folder)",
            "per_window_value": "distance_squared (signed MMD^2)",
            "median": "median over windows of sqrt(max(MMD^2, 0))",
            "mean": "sqrt(max(mean over windows of MMD^2, 0))",
            "responds": "summary distance > 0",
            "n_windows_per_condition": sorted(int(n) for n in table.n_windows.unique()),
            "check_against_summary_csv": f"largest difference {worst:.3g}",
        }, handle, sort_keys=False)

    pd.set_option("display.width", 200)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(f"Written to {out_dir}")


if __name__ == "__main__":
    main()
