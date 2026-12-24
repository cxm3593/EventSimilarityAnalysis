"""Combined perturbation figure, standard and unbiased perturbation MMD, in the notebook style.

Recreates the median combined overview of notebook/perturbation.ipynb
(output/perturbation/figures/perturbation_overview_median.html) twice, from an
unbiased_perturbation_mmd run:

- perturbation_overview_median_standard.html: MMD from the run's standard/ folder. Same
  data and style as the original figure, plus a dotted line in each recording's colour
  where the standard MMD is negative: the median over windows of the signed distance,
  sign(MMD^2) * sqrt(|MMD^2|), drawn where it falls below zero.
- perturbation_overview_median_unbiased.html: MMD from the run's unbiased/ folder.

It also recreates the notebook's single-perturbation figures (the ones in paper/Images),
as <perturbation>_median_standard.html and <perturbation>_median_unbiased.html, with the
same dotted lines in the standard versions.

SWD and Chamfer come from the original source runs in both figures, since the rerun
covers MMD only. Scaling comes from its own two runs of 23 December 2026, made with the
corrected disk centre (docs/known-issues.md, issue 2). The plotting functions are copied unchanged from the notebook, which is
not edited. Before plotting, the standard medians are checked against the original runs.

    python analysis/unbiased_perturbation_mmd_figures.py output/perturbation/unbiased_perturbation_mmd_<run_id>
"""

import argparse
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from analysis.consolidate_perturbation import completed_config, read_yaml, settings_signature, validate_trial  # noqa: E402

RESULTS_ROOT = REPO / "output" / "perturbation"
UPDATED_RUN = RESULTS_ROOT / "spatial_20260922_181016_100519"
SUITE_RUN = RESULTS_ROOT / "sampling_noise_20260921_210141_079777"
TEMPORAL_RUN = RESULTS_ROOT / "temporal_20260923_175125_279651"
# Scaling with the corrected disk centre. It replaces the scaling part of UPDATED_RUN
# (SWD and Chamfer) and of the November MMD run.
SCALING_RUN = RESULTS_ROOT / "scaling_20261223_192609_516894"
SCALING_MMD_RUN = RESULTS_ROOT / "unbiased_perturbation_mmd_scaling_20261223_193447"

# --- Copied from notebook/perturbation.ipynb (cell 1) -------------------------------
FREQUENCIES = ["F1", "F2", "F3", "F4", "F5"]
FREQUENCY_COLOURS = {
    "F1": "#d1352b", "F2": "#e07b28", "F3": "#2f9e44",
    "F4": "#1f6fb4", "F5": "#7b3ea1",
}
METRIC_ORDER = ["mmd_rbf03", "mmd_rbf15", "mmd_rbf75", "swd", "chamfer"]
METRIC_LABELS = {
    "mmd_rbf03": "MMD RBF-3", "mmd_rbf15": "MMD RBF-15",
    "mmd_rbf75": "MMD RBF-75", "swd": "SWD", "chamfer": "Chamfer",
}
MODIFIER_ORDER = [
    "spatial_offset", "spatial_scaling", "spatial_jitter",
    "subsampling", "uniform_noise", "temporal_offset",
]
MODIFIER_LABELS = {
    "spatial_offset": "Spatial offset x+y<br>(pixels per axis)",
    "spatial_scaling": "Spatial scaling<br>(factor)",
    "spatial_jitter": "Spatial jitter<br>(max pixels per axis)",
    "subsampling": "Subsampling<br>(retained fraction)",
    "uniform_noise": "Uniform noise<br>(added/original count)",
    "temporal_offset": "Temporal phase offset<br>(rotation degrees)",
}
MAGNITUDE_LABELS = {
    "spatial_offset": "Offset per axis (px)",
    "spatial_scaling": "Scale factor",
    "spatial_jitter": "Maximum jitter per axis (px)",
    "subsampling": "Retained fraction",
    "uniform_noise": "Added/original event ratio",
    "temporal_offset": "Rotation offset (degrees)",
}
SHOW_WINDOW_SPREAD = True
# -------------------------------------------------------------------------------------

MMD_METRICS = METRIC_ORDER[:3]
TRIALS = [f"optical_chopper_data_f{i}" for i in range(1, 6)]
ESTIMATOR_TITLES = {"standard": "standard MMD", "unbiased": "unbiased perturbation MMD"}


def load_original_summary() -> pd.DataFrame:
    """The notebook's validated summary of the three source runs (cell 3, shortened)."""
    sources = {m: UPDATED_RUN if m.startswith("spatial") else SUITE_RUN for m in MODIFIER_ORDER}
    sources["temporal_offset"] = TEMPORAL_RUN
    sources["spatial_scaling"] = SCALING_RUN
    signature = settings_signature(read_yaml(UPDATED_RUN / "run_config.yaml"))
    # The scaling run measured SWD and Chamfer only; all other settings must agree.
    scaling_signature = {**signature, "metric_settings": {
        key: signature["metric_settings"][key] for key in ("swd", "chamfer")}}
    if settings_signature(completed_config(SCALING_RUN)) != scaling_signature:
        raise ValueError(f"Source run uses incompatible measurement settings: {SCALING_RUN}")
    for source in (SUITE_RUN, TEMPORAL_RUN):
        if settings_signature(completed_config(source)) != signature:
            raise ValueError(f"Source run uses incompatible measurement settings: {source}")
    blocks = [validate_trial(sources[method], trial, method,
                             scaling_signature if method == "spatial_scaling" else signature)[0]
              for trial, method in product(TRIALS, MODIFIER_ORDER)]
    return pd.concat(blocks, ignore_index=True)


def mmd_run(run_dir: Path, method: str) -> Path:
    """The MMD run that holds a perturbation: scaling has its own corrected run."""
    return SCALING_MMD_RUN if method == "spatial_scaling" else run_dir


def load_rerun_summary(run_dir: Path, estimator: str) -> pd.DataFrame:
    blocks = []
    for trial, method in product(TRIALS, MODIFIER_ORDER):
        source = mmd_run(run_dir, method) / estimator
        block = pd.read_csv(source / trial / method / "summary.csv")
        block["source_run"] = str(source.resolve())
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)


def with_frequency(summary: pd.DataFrame) -> pd.DataFrame:
    summary = summary.copy()
    summary["frequency"] = summary.trial.str.extract(r"_f([1-5])$", expand=False).map(lambda n: f"F{n}")
    return summary


def combined_summary(original: pd.DataFrame, rerun: pd.DataFrame) -> pd.DataFrame:
    """SWD and Chamfer from the original runs, MMD from the rerun."""
    keep = original[~original.metric.isin(MMD_METRICS)]
    mmd = rerun[rerun.metric.isin(MMD_METRICS)]
    summary = with_frequency(pd.concat([keep, mmd], ignore_index=True))
    keys = ["perturbation", "metric", "frequency", "magnitude"]
    if summary.duplicated(keys).any():
        raise ValueError("Duplicate summary conditions found.")
    expected = set(product(MODIFIER_ORDER, METRIC_ORDER, FREQUENCIES))
    if set(summary[["perturbation", "metric", "frequency"]].itertuples(index=False, name=None)) != expected:
        raise ValueError("Missing or unexpected perturbation/metric/recording groups.")
    if not np.isfinite(summary.median_distance).all():
        raise ValueError("Non-finite summary medians found.")
    return summary


def check_standard_matches(original: pd.DataFrame, standard: pd.DataFrame) -> float:
    keys = ["trial", "perturbation", "metric", "magnitude"]
    cols = ["median_distance", "q05_distance", "q95_distance"]
    a = original[original.metric.isin(MMD_METRICS)].set_index(keys)[cols].sort_index()
    # The original scaling run has no MMD, so there is nothing to compare for scaling.
    b = standard[standard.metric.isin(MMD_METRICS) & (standard.perturbation != "spatial_scaling")]
    b = b.set_index(keys)[cols].sort_index()
    if not a.index.equals(b.index):
        raise ValueError("Standard rerun and original runs cover different conditions.")
    difference = float((a - b).abs().to_numpy().max())
    if difference > 1e-6:
        raise ValueError(f"Standard rerun differs from the original runs by {difference:.3g}")
    return difference


def signed_distance_medians(run_dir: Path) -> pd.DataFrame:
    """Median over windows of sign(MMD^2) * sqrt(|MMD^2|), standard estimator."""
    blocks = []
    for trial, method in product(TRIALS, MODIFIER_ORDER):
        results = pd.read_csv(mmd_run(run_dir, method) / "standard" / trial / method / "results.csv",
                              usecols=["trial", "perturbation", "magnitude", "metric",
                                       "distance_squared", "status"])
        results = results[results.status == "ok"]
        results["signed_distance"] = (np.sign(results.distance_squared)
                                      * np.sqrt(np.abs(results.distance_squared)))
        blocks.append(results.groupby(["trial", "perturbation", "metric", "magnitude"],
                                      as_index=False).signed_distance.median())
    return with_frequency(pd.concat(blocks, ignore_index=True))


# --- Copied unchanged from notebook/perturbation.ipynb (cells 5 and 7) ---------------
def add_recording_curve(figure, block, row, col, modifier, frequency, show_spread):
    """Add one recording's mean curve and optional descriptive window whiskers."""
    block = block.sort_values("magnitude")
    colour = FREQUENCY_COLOURS[frequency]
    if show_spread:
        # Separate segments preserve the actual quantiles even when the mean is
        # outside their interval (possible for strongly skewed/clamped results).
        whisker_x = np.column_stack([
            block.magnitude, block.magnitude, np.full(len(block), np.nan)
        ]).ravel()
        whisker_y = np.column_stack([
            block.q05_distance, block.q95_distance, np.full(len(block), np.nan)
        ]).ravel()
        figure.add_trace(go.Scatter(
            x=whisker_x, y=whisker_y, mode="lines",
            line=dict(color=colour, width=0.6), opacity=0.45,
            legendgroup=frequency, showlegend=False, hoverinfo="skip",
        ), row=row, col=col)
    figure.add_trace(go.Scatter(
        x=block.magnitude, y=block.mean_distance, mode="lines+markers",
        name=frequency, legendgroup=frequency,
        showlegend=(row == 1 and col == 1),
        line=dict(color=colour, width=1.8), marker=dict(size=4),
        customdata=block[[
            "q05_distance", "q95_distance", "n_valid",
            "n_excluded", "mean_distance_squared", "source_run",
        ]].to_numpy(),
        hovertemplate=(
            frequency + "<br>" + MAGNITUDE_LABELS[modifier] + ": %{x:g}"
            "<br>Mean distance: %{y:.5g}"
            "<br>Window 5–95%: %{customdata[0]:.5g} – %{customdata[1]:.5g}"
            "<br>Valid: %{customdata[2]:,.0f}; excluded: %{customdata[3]:,.0f}"
            "<br>Mean signed MMD² (MMD only): %{customdata[4]:.5g}"
            "<br>Run: %{customdata[5]}<extra></extra>"
        ),
    ), row=row, col=col)


def add_metric_panel(figure, summary, modifier, metric, row, col, show_spread):
    """Populate one perturbation/metric panel with F1–F5 in the original colours."""
    panel = summary[
        (summary.perturbation == modifier) & (summary.metric == metric)
    ]
    for frequency in FREQUENCIES:
        block = panel[panel.frequency == frequency]
        add_recording_curve(figure, block, row, col, modifier, frequency, show_spread)
    figure.update_yaxes(rangemode="tozero", row=row, col=col)
    if col == 1:
        figure.update_yaxes(title_text=MODIFIER_LABELS[modifier], row=row, col=col)
    if modifier == "temporal_offset":
        figure.update_xaxes(tickvals=[0, 90, 180, 270, 360], row=row, col=col)


def perturbation_overview(summary, show_spread=True):
    """Build a six-row, five-column overview without recomputing any metrics."""
    figure = make_subplots(
        rows=len(MODIFIER_ORDER), cols=len(METRIC_ORDER),
        horizontal_spacing=0.035, vertical_spacing=0.055,
        column_titles=[METRIC_LABELS[metric] for metric in METRIC_ORDER],
    )
    panels = product(enumerate(MODIFIER_ORDER, 1), enumerate(METRIC_ORDER, 1))
    for (row, modifier), (col, metric) in panels:
        add_metric_panel(figure, summary, modifier, metric, row, col, show_spread)
    spread_note = "; whiskers: window 5–95%" if show_spread else ""
    figure.update_layout(
        title=(
            "Perturbation responses across F1–F5"
            "<br><sup>5 ms windows; mean distance in raw metric units; colour identifies recording"
            + spread_note + "</sup>"
        ),
        template="plotly_white", height=225 * len(MODIFIER_ORDER), width=1250,
        margin=dict(l=155, r=145, t=105, b=50),
        legend=dict(orientation="v", xanchor="left", x=1.01,
                    yanchor="top", y=1.0, title_text="Recording"),
    )
    return figure


def median_view(summary):
    """Same rows, with the window median in the column the plotting helpers read."""
    if not np.isfinite(summary.median_distance).all():
        raise ValueError("Non-finite summary medians found; inspect exclusions.")
    return summary.assign(mean_distance=summary.median_distance)


def single_perturbation_figure(summary, modifier, show_spread=True):
    """Plot one non-temporal perturbation with a column for each metric."""
    figure = make_subplots(
        rows=1, cols=len(METRIC_ORDER), horizontal_spacing=0.045,
        column_titles=[METRIC_LABELS[metric] for metric in METRIC_ORDER],
    )
    x_label = MAGNITUDE_LABELS[modifier]
    if modifier == "spatial_jitter":
        x_label = "Maximum jitter<br>per axis (px)"
    for col, metric in enumerate(METRIC_ORDER, 1):
        add_metric_panel(figure, summary, modifier, metric, 1, col, show_spread)
        figure.update_xaxes(title_text=x_label, row=1, col=col)
        figure.update_yaxes(title_text="Mean distance" if col == 1 else None, row=1, col=col)
    spread_note = "; whiskers: window 5–95%" if show_spread else ""
    title = MODIFIER_LABELS[modifier].split("<br>")[0]
    figure.update_layout(
        title=(
            f"{title}: responses across F1–F5"
            "<br><sup>5 ms windows; mean distance in raw metric units"
            + spread_note + "</sup>"
        ),
        template="plotly_white", width=1450, height=420,
        margin=dict(l=80, r=140, t=105, b=85),
        legend=dict(orientation="v", xanchor="left", x=1.01,
                    yanchor="top", y=1.0, title_text="Recording"),
    )
    return figure


def temporal_offset_figure(summary, show_spread=True):
    """Plot phase response with one wide row per metric and a shared degree axis."""
    figure = make_subplots(
        rows=len(METRIC_ORDER), cols=1, shared_xaxes=True,
        vertical_spacing=0.045,
        subplot_titles=[METRIC_LABELS[metric] for metric in METRIC_ORDER],
    )
    for row, metric in enumerate(METRIC_ORDER, 1):
        add_metric_panel(
            figure, summary, "temporal_offset", metric, row, 1, show_spread
        )
        figure.update_yaxes(title_text="Mean distance", row=row, col=1)
        figure.update_xaxes(
            tickvals=list(range(0, 361, 45)), range=[0, 360], row=row, col=1
        )
    figure.update_xaxes(
        title_text=MAGNITUDE_LABELS["temporal_offset"],
        row=len(METRIC_ORDER), col=1,
    )
    spread_note = "; whiskers: window 5–95%" if show_spread else ""
    figure.update_layout(
        title=(
            "Temporal phase offset: responses across F1–F5"
            "<br><sup>5 ms windows; mean distance in raw metric units"
            + spread_note + "</sup>"
        ),
        template="plotly_white", width=1450, height=1150,
        margin=dict(l=85, r=140, t=105, b=65),
        legend=dict(orientation="v", xanchor="left", x=1.01,
                    yanchor="top", y=1.0, title_text="Recording"),
    )
    return figure


def label_as_median(figure):
    """Relabel a figure built from median_view: title, axis titles and hover text."""
    def swap(text):
        return (text.replace("Mean distance", "Median distance")
                    .replace("mean distance", "median distance")
                    .replace("mean curve", "median curve"))
    figure.update_layout(title_text=swap(figure.layout.title.text))
    figure.for_each_yaxis(lambda axis: axis.update(title_text=swap(axis.title.text))
                          if axis.title.text else None)
    figure.for_each_trace(lambda trace: trace.update(hovertemplate=swap(trace.hovertemplate))
                          if trace.hovertemplate else None)
    return figure
# -------------------------------------------------------------------------------------


def negative_part(values: np.ndarray) -> np.ndarray:
    """Values below zero, plus their neighbours so the dotted line meets the solid one."""
    below = values < 0
    keep = below | np.r_[below[1:], False] | np.r_[False, below[:-1]]
    return np.where(keep, values, np.nan)


def overview_panels():
    """(modifier, metric, row, col) of every MMD panel in the combined overview."""
    return [(modifier, metric, row, col)
            for (row, modifier), (col, metric) in product(enumerate(MODIFIER_ORDER, 1),
                                                          enumerate(MMD_METRICS, 1))]


def single_panels(modifier):
    """MMD panels of a single-perturbation figure: columns, or rows for temporal offset."""
    if modifier == "temporal_offset":
        return [(modifier, metric, row, 1) for row, metric in enumerate(MMD_METRICS, 1)]
    return [(modifier, metric, 1, col) for col, metric in enumerate(MMD_METRICS, 1)]


def add_negative_lines(figure, signed: pd.DataFrame, panels):
    """Dotted line per recording where the standard MMD's median signed distance is < 0."""
    shown = False
    for modifier, metric, row, col in panels:
        panel = signed[(signed.perturbation == modifier) & (signed.metric == metric)]
        for frequency in FREQUENCIES:
            block = panel[panel.frequency == frequency].sort_values("magnitude")
            y = negative_part(block.signed_distance.to_numpy())
            if np.isnan(y).all():
                continue
            figure.add_trace(go.Scatter(
                x=block.magnitude, y=y, mode="lines", name="Below zero: median −√|MMD²|",
                legendgroup="negative", showlegend=not shown, legendrank=1001,
                line=dict(color=FREQUENCY_COLOURS[frequency], width=1.8, dash="dot"),
                hovertemplate=(frequency + "<br>" + MAGNITUDE_LABELS[modifier] + ": %{x:g}"
                               "<br>Median signed distance: %{y:.5g}<extra></extra>"),
            ), row=row, col=col)
            shown = True


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    out_dir = run_dir / "figures"
    out_dir.mkdir(exist_ok=True)

    original = load_original_summary()
    standard = load_rerun_summary(run_dir, "standard")
    difference = check_standard_matches(original, standard)
    print(f"Standard rerun vs original runs, largest MMD median/percentile difference: {difference:.3g}")

    signed = signed_distance_medians(run_dir)
    for estimator in ("standard", "unbiased"):
        rerun = standard if estimator == "standard" else load_rerun_summary(run_dir, "unbiased")
        summary = median_view(combined_summary(original, rerun))
        figures = {"perturbation_overview": (perturbation_overview(summary, SHOW_WINDOW_SPREAD),
                                             overview_panels())}
        for modifier in MODIFIER_ORDER:
            figure = (temporal_offset_figure(summary, SHOW_WINDOW_SPREAD) if modifier == "temporal_offset"
                      else single_perturbation_figure(summary, modifier, SHOW_WINDOW_SPREAD))
            figures[modifier] = (figure, single_panels(modifier))
        for name, (figure, panels) in figures.items():
            figure = label_as_median(figure)
            title = figure.layout.title.text.replace(
                "responses across F1–F5", f"responses across F1–F5, {ESTIMATOR_TITLES[estimator]}")
            if estimator == "standard":
                add_negative_lines(figure, signed, panels)
                title = title.replace("</sup>", "; dotted: median signed distance where below zero</sup>")
            figure.update_layout(title_text=title)
            path = out_dir / f"{name}_median_{estimator}.html"
            figure.write_html(path, include_plotlyjs=True)
            print(f"Wrote {path}")


if __name__ == "__main__":
    main()
