"""Methodology figure: standard against unbiased perturbation MMD, translation and jitter.

Two rows (translation, jitter) by six columns: for each MMD kernel in turn, the standard
estimator and then the unbiased perturbation estimator (RBF-3 standard, RBF-3 unbiased,
RBF-15 standard, ...). The two columns of a kernel share their y-axis range, so the
estimators are compared at the same height. Every panel shows F1-F5 in the notebook
colours.

- Standard panels: one curve per recording, solid where the median distance over
  windows is above zero, dotted where the median signed distance
  sign(MMD^2) * sqrt(|MMD^2|) is below zero, which it shows instead of the clamped zero.
  The two parts meet at the interpolated zero crossing.
- Unbiased perturbation panels: the median distance over windows.

Translation is shown up to 9 pixels per axis, where the two estimators differ; jitter
over its full range. The window percentile bars are left out.

Reads an unbiased_perturbation_mmd run and writes
<run_dir>/figures/mmd_estimator_comparison_median.html. Reuses the loading helpers of
analysis/unbiased_perturbation_mmd_figures.py without changing them.

    python analysis/unbiased_perturbation_mmd_method_figure.py output/perturbation/unbiased_perturbation_mmd_<run_id>
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from analysis.unbiased_perturbation_mmd_figures import (  # noqa: E402
    FREQUENCIES, FREQUENCY_COLOURS, MAGNITUDE_LABELS, METRIC_LABELS, MMD_METRICS,
    load_rerun_summary, signed_distance_medians, with_frequency,
)

MAX_MAGNITUDE = {"spatial_offset": 9.0, "spatial_jitter": 16.0}
MODIFIERS = ["spatial_offset", "spatial_jitter"]
MODIFIER_TITLES = {"spatial_offset": "Translation<br>Median distance",
                   "spatial_jitter": "Jitter<br>Median distance"}
ESTIMATOR_NAMES = {"standard": "standard", "unbiased": "unbiased perturbation"}
COLUMNS = [(metric, estimator, f"{METRIC_LABELS[metric]}<br>{ESTIMATOR_NAMES[estimator]}")
           for metric in MMD_METRICS for estimator in ("standard", "unbiased")]
X_LABELS = {"spatial_offset": "Offset per axis (px)", "spatial_jitter": "Max jitter per axis (px)"}
KEY_COLOUR = "#555555"


def split_at_zero(x, y):
    """Negative and non-negative parts of one curve, joined at the interpolated zero crossing."""
    neg_x, neg_y, pos_x, pos_y = [], [], [], []
    for i in range(len(x)):
        if i > 0 and (y[i - 1] < 0) != (y[i] < 0):
            cross = x[i - 1] + (x[i] - x[i - 1]) * (-y[i - 1]) / (y[i] - y[i - 1])
            for part_x, part_y in ((neg_x, neg_y), (pos_x, pos_y)):
                part_x.append(cross)
                part_y.append(0.0)
            # A gap so each part only joins the crossing it belongs to.
            (pos_x if y[i] < 0 else neg_x).append(None)
            (pos_y if y[i] < 0 else neg_y).append(None)
        part_x, part_y = (neg_x, neg_y) if y[i] < 0 else (pos_x, pos_y)
        part_x.append(x[i])
        part_y.append(y[i])
    return (neg_x, neg_y), (pos_x, pos_y)


def panel_curves(standard, unbiased, signed, modifier, estimator, metric):
    """{frequency: (magnitudes, values)} for one panel, limited to the shown range."""
    keep = lambda frame: frame[(frame.perturbation == modifier) & (frame.metric == metric)
                               & (frame.magnitude <= MAX_MAGNITUDE[modifier])]
    curves = {}
    for frequency in FREQUENCIES:
        pick = lambda frame: keep(frame)[keep(frame).frequency == frequency].sort_values("magnitude")
        if estimator == "unbiased":
            u = pick(unbiased)
            curves[frequency] = (u.magnitude.to_numpy(), u.median_distance.to_numpy())
            continue
        s, g = pick(standard), pick(signed)
        if not np.array_equal(s.magnitude.to_numpy(), g.magnitude.to_numpy()):
            raise ValueError("Standard summary and signed medians cover different magnitudes.")
        signed_y = g.signed_distance.to_numpy()
        curves[frequency] = (s.magnitude.to_numpy(),
                             np.where(signed_y < 0, signed_y, s.median_distance.to_numpy()))
    return curves


def add_panel(figure, curves, modifier, estimator, row, col):
    label = "standard" if estimator == "standard" else "unbiased perturbation"
    for frequency, (x, y) in curves.items():
        colour = FREQUENCY_COLOURS[frequency]
        hover = (f"{frequency} · {label}<br>{MAGNITUDE_LABELS[modifier]}: %{{x:g}}"
                 "<br>Median distance: %{y:.5g}<extra></extra>")
        first = row == 1 and col == 1
        if estimator == "unbiased":
            figure.add_trace(go.Scatter(
                x=x, y=y, mode="lines+markers", name=frequency, legendgroup=frequency,
                showlegend=False, line=dict(color=colour, width=1.8), marker=dict(size=4),
                hovertemplate=hover,
            ), row=row, col=col)
            continue
        (neg_x, neg_y), (pos_x, pos_y) = split_at_zero(x.tolist(), y.tolist())
        figure.add_trace(go.Scatter(
            x=pos_x, y=pos_y, mode="lines", name=frequency, legendgroup=frequency,
            showlegend=first, legendrank=10, line=dict(color=colour, width=1.8), hoverinfo="skip",
        ), row=row, col=col)
        if neg_x:
            figure.add_trace(go.Scatter(
                x=neg_x, y=neg_y, mode="lines", legendgroup=frequency, showlegend=False,
                line=dict(color=colour, width=1.8, dash="dot"), hoverinfo="skip",
            ), row=row, col=col)
        figure.add_trace(go.Scatter(
            x=x, y=y, mode="markers", legendgroup=frequency, showlegend=False,
            marker=dict(size=4, color=colour), hovertemplate=hover.replace(
                "Median distance", "Median distance (signed where below zero)"),
        ), row=row, col=col)


def comparison_figure(standard, unbiased, signed):
    """One row per perturbation; per kernel, a standard and an unbiased column side by side."""
    figure = make_subplots(
        rows=len(MODIFIERS), cols=len(COLUMNS),
        horizontal_spacing=0.03, vertical_spacing=0.17,
        column_titles=[title for _, _, title in COLUMNS],
    )
    figure.add_trace(go.Scatter(
        x=[None], y=[None], mode="lines", name="Standard MMD below zero:<br>median −√|MMD²|",
        line=dict(color=KEY_COLOUR, width=1.8, dash="dot"), legendrank=20,
    ), row=1, col=1)
    for row, modifier in enumerate(MODIFIERS, 1):
        panels = {col: panel_curves(standard, unbiased, signed, modifier, estimator, metric)
                  for col, (metric, estimator, _) in enumerate(COLUMNS, 1)}
        for col, (metric, estimator, _) in enumerate(COLUMNS, 1):
            add_panel(figure, panels[col], modifier, estimator, row, col)
            figure.update_xaxes(range=[0, MAX_MAGNITUDE[modifier]],
                                title_text=X_LABELS[modifier], row=row, col=col)
        # The same y range for the two estimators of each kernel.
        for pair in ((1, 2), (3, 4), (5, 6)):
            values = np.concatenate([y for col in pair for _, y in panels[col].values()])
            low, high = min(values.min(), 0.0), values.max()
            pad = 0.06 * (high - low)
            for col in pair:
                figure.update_yaxes(range=[low - pad, high + pad], row=row, col=col)
        figure.update_yaxes(title_text=MODIFIER_TITLES[modifier], row=row, col=1)
    figure.update_yaxes(zeroline=True, zerolinecolor="#888888", zerolinewidth=1)
    figure.update_layout(
        title=(
            "Standard and unbiased perturbation MMD across F1–F5"
            "<br><sup>5 ms windows; median distance over windows in raw metric units; colour "
            "identifies recording; the two estimators of each kernel share their y-axis range</sup>"
        ),
        template="plotly_white", width=1400, height=720,
        margin=dict(l=90, r=210, t=130, b=70),
        legend=dict(orientation="v", xanchor="left", x=1.01, yanchor="top", y=1.0,
                    title_text="Recording"),
    )
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    out_dir = run_dir / "figures"
    out_dir.mkdir(exist_ok=True)

    standard = with_frequency(load_rerun_summary(run_dir, "standard"))
    unbiased = with_frequency(load_rerun_summary(run_dir, "unbiased"))
    signed = signed_distance_medians(run_dir)
    figure = comparison_figure(standard, unbiased, signed)
    path = out_dir / "mmd_estimator_comparison_median.html"
    figure.write_html(path, include_plotlyjs=True)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
