"""Perturbation figures with the mean over windows instead of the median.

Same figures as analysis/unbiased_perturbation_mmd_figures.py (unbiased perturbation MMD)
and analysis/unbiased_perturbation_mmd_method_figure.py, with every curve the mean over
windows:

- MMD: sqrt(max(mean over windows of the signed MMD^2, 0)). The signed per-window MMD^2
  (distance_squared) is averaged with its negative values kept, and the square root is
  taken once, at the end.
- SWD and Chamfer: the plain mean over windows of the per-window distance.
- The vertical bars are unchanged: the 5th to 95th percentile of the per-window distances.
- The three MMD kernels of each perturbation share one y-axis range, so their heights can
  be compared; SWD and Chamfer keep their own axes.
- Subsampling is plotted as retained events in percent on a reversed axis, 100 on the
  left to 25 on the right, so that no change is on the left as for the other perturbations.

Outputs, in <run_dir>/figures_mean/ or the folder given with --output:
    perturbation_overview_mean_unbiased.html     all perturbations, all five metrics
    <perturbation>_mean_unbiased.html            one figure per perturbation
    mmd_estimator_comparison_mean.html           Methodology figure, standard vs unbiased;
                                                 standard curves dotted where the mean
                                                 signed MMD^2 is below zero, drawn as
                                                 -sqrt(|mean MMD^2|)
    run_config.yaml

The plotting functions are imported from the two scripts above, which are not changed.

    python analysis/unbiased_perturbation_mmd_mean_figures.py output/perturbation/unbiased_perturbation_mmd_<run_id>
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from analysis.unbiased_perturbation_mmd_figures import (  # noqa: E402
    MAGNITUDE_LABELS, METRIC_ORDER, MODIFIER_LABELS, MMD_METRICS, MODIFIER_ORDER, SCALING_MMD_RUN, SCALING_RUN,
    SHOW_WINDOW_SPREAD, combined_summary, load_original_summary,
    load_rerun_summary, perturbation_overview, single_perturbation_figure,
    temporal_offset_figure, with_frequency,
)
from analysis.unbiased_perturbation_mmd_method_figure import comparison_figure  # noqa: E402

SPREAD_OLD = "; whiskers: window 5–95%"
SPREAD_NEW = "; vertical bars: window 5–95%"
MMD_NOTE = "; MMD: √max(mean of signed MMD², 0)"
SUBSAMPLING_TICKS = [100, 75, 50, 25]

# Subsampling as retained events in percent. These dicts belong to the imported module;
# they are changed here in memory only, so that its plotting functions use the new labels.
MAGNITUDE_LABELS["subsampling"] = "Retained events (%)"
MODIFIER_LABELS["subsampling"] = "Subsampling<br>(retained events, %)"


def mmd_mean_distance(summary: pd.DataFrame) -> pd.DataFrame:
    """MMD rows get sqrt(max(mean signed MMD^2, 0)) in mean_distance; SWD/Chamfer keep their mean."""
    summary = summary.copy()
    mmd = summary.metric.isin(MMD_METRICS)
    if not np.isfinite(summary.loc[mmd, "mean_distance_squared"]).all():
        raise ValueError("Non-finite mean MMD^2 found.")
    if not np.isfinite(summary.mean_distance).all():
        raise ValueError("Non-finite mean distance found.")
    summary.loc[mmd, "mean_distance"] = np.sqrt(np.maximum(summary.loc[mmd, "mean_distance_squared"], 0.0))
    return summary


def subsampling_in_percent(summary: pd.DataFrame) -> pd.DataFrame:
    summary = summary.copy()
    rows = summary.perturbation == "subsampling"
    summary.loc[rows, "magnitude"] = (summary.loc[rows, "magnitude"] * 100).round(6)
    return summary


def share_mmd_axes(figure, cells):
    """Give every (row, col) cell in each group one y-range, 0 to the largest value plotted
    in the group (curves and window bars), plus 5% headroom."""
    for group in cells:
        top = 0.0
        for row, col in group:
            for trace in figure.select_traces(row=row, col=col):
                values = np.array([v for v in trace.y if v is not None], dtype=float)
                if values.size and np.isfinite(values).any():
                    top = max(top, np.nanmax(values))
        for row, col in group:
            figure.update_yaxes(range=[0, 1.05 * top], autorange=False, row=row, col=col)


def reverse_subsampling_axis(figure, cells):
    for row, col in cells:
        figure.update_xaxes(autorange="reversed", tickvals=SUBSAMPLING_TICKS, tickangle=0, row=row, col=col)


def retitle(figure, estimator_note: str):
    title = (figure.layout.title.text
             .replace("responses across F1–F5", f"responses across F1–F5, {estimator_note}")
             .replace(SPREAD_OLD, SPREAD_NEW)
             .replace("</sup>", MMD_NOTE + "</sup>"))
    figure.update_layout(title_text=title)
    return figure


def perturbation_figures(run_dir: Path, out_dir: Path) -> pd.DataFrame:
    original = load_original_summary()
    unbiased = load_rerun_summary(run_dir, "unbiased")
    summary = subsampling_in_percent(mmd_mean_distance(combined_summary(original, unbiased)))
    mmd_cols = [METRIC_ORDER.index(metric) + 1 for metric in MMD_METRICS]

    overview = perturbation_overview(summary, SHOW_WINDOW_SPREAD)
    share_mmd_axes(overview, [[(row, col) for col in mmd_cols] for row in range(1, len(MODIFIER_ORDER) + 1)])
    sub_row = MODIFIER_ORDER.index("subsampling") + 1
    reverse_subsampling_axis(overview, [(sub_row, col) for col in range(1, len(METRIC_ORDER) + 1)])
    figures = {"perturbation_overview": overview}
    for modifier in MODIFIER_ORDER:
        if modifier == "temporal_offset":
            figure = temporal_offset_figure(summary, SHOW_WINDOW_SPREAD)
            share_mmd_axes(figure, [[(row, 1) for row in mmd_cols]])
        else:
            figure = single_perturbation_figure(summary, modifier, SHOW_WINDOW_SPREAD)
            share_mmd_axes(figure, [[(1, col) for col in mmd_cols]])
            if modifier == "subsampling":
                reverse_subsampling_axis(figure, [(1, col) for col in range(1, len(METRIC_ORDER) + 1)])
        figures[modifier] = figure
    for name, figure in figures.items():
        retitle(figure, "unbiased perturbation MMD")
        path = out_dir / f"{name}_mean_unbiased.html"
        figure.write_html(path, include_plotlyjs=True)
        print(f"Wrote {path}")
    return summary


def estimator_figure(run_dir: Path, out_dir: Path) -> None:
    """The Methodology figure, with means. comparison_figure reads median_distance, and for the
    standard panels signed_distance below zero, so both are filled with the mean-based values."""
    frames = {}
    for estimator in ("standard", "unbiased"):
        frame = with_frequency(load_rerun_summary(run_dir, estimator))
        frame = frame[frame.metric.isin(MMD_METRICS)].copy()
        frame["median_distance"] = np.sqrt(np.maximum(frame.mean_distance_squared, 0.0))
        frames[estimator] = frame
    signed = frames["standard"][["trial", "perturbation", "metric", "magnitude", "frequency"]].copy()
    m = frames["standard"].mean_distance_squared
    signed["signed_distance"] = np.sign(m) * np.sqrt(np.abs(m))
    figure = comparison_figure(frames["standard"], frames["unbiased"], signed)

    def swap(text):
        return (text.replace("Median distance", "Mean distance")
                    .replace("median distance", "mean distance")
                    .replace("median −√|MMD²|", "−√|mean MMD²|")
                    .replace("</sup>", MMD_NOTE + "</sup>", 1))
    figure.update_layout(title_text=swap(figure.layout.title.text))
    figure.for_each_yaxis(lambda axis: axis.update(title_text=swap(axis.title.text))
                          if axis.title.text else None)
    figure.for_each_trace(lambda trace: trace.update(
        name=swap(trace.name) if trace.name else trace.name,
        hovertemplate=swap(trace.hovertemplate) if trace.hovertemplate else trace.hovertemplate))
    path = out_dir / "mmd_estimator_comparison_mean.html"
    figure.write_html(path, include_plotlyjs=True)
    print(f"Wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path, default=None, help="folder for the figures")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    out_dir = args.output.resolve() if args.output else run_dir / "figures_mean"
    out_dir.mkdir(parents=True, exist_ok=True)

    perturbation_figures(run_dir, out_dir)
    estimator_figure(run_dir, out_dir)
    with open(out_dir / "run_config.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump({
            "script": "analysis/unbiased_perturbation_mmd_mean_figures.py",
            "created": datetime.now().isoformat(timespec="seconds"),
            "source_run": str(run_dir),
            "scaling_runs": [SCALING_RUN.name, SCALING_MMD_RUN.name],
            "mmd_curve": "sqrt(max(mean over windows of signed MMD^2, 0)), unbiased perturbation MMD",
            "swd_chamfer_curve": "mean over windows of the per-window distance (original source runs)",
            "vertical_bars": "5th to 95th percentile of the per-window distances",
            "y_axes": "the three MMD kernels of each perturbation share one range; SWD and Chamfer their own",
            "subsampling_axis": "retained events (%), reversed: 100 left to 25 right",
            "estimator_comparison": "standard dotted where mean signed MMD^2 < 0, as -sqrt(|mean MMD^2|)",
        }, handle, sort_keys=False, allow_unicode=True)


if __name__ == "__main__":
    main()
