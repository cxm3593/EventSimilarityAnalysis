"""Figures of the MMD kernel jitter study, from a run of compute.py.

- test1.html: MMD distance against kernel size at 16 px of jitter (median over windows,
  bars from the 5th to the 95th percentile), with the matching kernel size marked.
- test2.html: left, the same curves for every jitter range on log axes, each with its
  matching kernel size marked; right, matching kernel size against jitter range.

- overview.png: the same content as a static matplotlib image.

Zero distances cannot be drawn on a log axis and are left out of test2.html.

    python analysis/mmd_kernel_jitter_study/figures.py output/mmd_kernel_jitter_study/<run_id>
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

TICKS = [1, 2, 3, 5, 10, 15, 20, 30, 50, 75, 100, 150, 300]
# One hue, light to dark, because the jitter ranges are ordered.
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0a2a54"]
MARK = "#d1352b"


def test1(summary, best):
    block = summary[summary.jitter_px == 16].sort_values("kernel_px")
    peak = best[best.jitter_px == 16].iloc[0]
    figure = go.Figure(go.Scatter(
        x=block.kernel_px, y=block.median_distance, mode="lines+markers", name="Median over windows",
        line=dict(color=RAMP[2], width=2), marker=dict(size=8),
        error_y=dict(type="data", symmetric=False, array=block.q95_distance - block.median_distance,
                     arrayminus=block.median_distance - block.q05_distance, thickness=1, width=0),
        hovertemplate="Kernel %{x} px<br>Median distance %{y:.5f}<extra></extra>"))
    figure.add_trace(go.Scatter(
        x=[peak.matching_kernel_px], y=[peak.median_distance], mode="markers+text",
        name="Matching kernel size", marker=dict(size=14, color=MARK, symbol="star"),
        text=[f"{peak.matching_kernel_px:g} px"], textposition="top center", hoverinfo="skip"))
    figure.update_layout(
        title="Test 1: one jitter range (16 px), many kernel sizes"
              "<br><sup>F1, 392 windows; bars: 5th to 95th percentile over windows</sup>",
        template="plotly_white", width=850, height=520,
        legend=dict(x=0.99, xanchor="right", y=0.98, yanchor="top"))
    figure.update_xaxes(type="log", title="Kernel size (px)", tickvals=TICKS, ticktext=[str(t) for t in TICKS])
    figure.update_yaxes(title="MMD distance", rangemode="tozero")
    return figure


def test2(summary, best):
    figure = make_subplots(rows=1, cols=2, column_widths=[0.6, 0.4], horizontal_spacing=0.1,
                           subplot_titles=["MMD distance against kernel size",
                                           "Matching kernel size against jitter range"])
    for colour, (jitter, block) in zip(RAMP, summary.groupby("jitter_px")):
        block = block[block.median_distance > 0].sort_values("kernel_px")
        figure.add_trace(go.Scatter(
            x=block.kernel_px, y=block.median_distance, mode="lines+markers", name=f"{jitter:g} px",
            line=dict(color=colour, width=2), marker=dict(size=6),
            hovertemplate=f"Jitter {jitter:g} px<br>Kernel %{{x}} px<br>Median distance %{{y:.5f}}<extra></extra>"),
            row=1, col=1)
    figure.add_trace(go.Scatter(
        x=best.matching_kernel_px, y=best.median_distance, mode="markers", name="Matching kernel size",
        marker=dict(size=13, color=MARK, symbol="star"), hoverinfo="skip"), row=1, col=1)
    figure.add_trace(go.Scatter(
        x=best.jitter_px, y=best.matching_kernel_px, mode="lines+markers+text", showlegend=False,
        line=dict(color=MARK, width=2), marker=dict(size=13, symbol="star"),
        text=[f"{k:g}" for k in best.matching_kernel_px], textposition="top center",
        hovertemplate="Jitter %{x} px<br>Matching kernel %{y} px<extra></extra>"), row=1, col=2)
    figure.update_xaxes(type="log", title="Kernel size (px)", tickvals=TICKS,
                        ticktext=[str(t) for t in TICKS], row=1, col=1)
    figure.update_yaxes(type="log", title="MMD distance", dtick=1, row=1, col=1)
    figure.update_xaxes(type="log", title="Jitter range (px)", tickvals=list(best.jitter_px),
                        ticktext=[f"{j:g}" for j in best.jitter_px], row=1, col=2)
    kernels = [5, 7, 10, 15, 20, 30, 50, 75]
    figure.update_yaxes(type="log", title="Matching kernel size (px)", tickvals=kernels,
                        ticktext=[str(k) for k in kernels], range=[0.69, 1.9], row=1, col=2)
    figure.update_layout(
        title="Test 2: matching kernel size at each jitter range"
              "<br><sup>F1, 392 windows; median over windows; 16 px is from Test 1; zero distances left out</sup>",
        template="plotly_white", width=1350, height=580, margin=dict(t=110, r=190),
        legend=dict(title="Jitter range", x=1.02, xanchor="left", y=1, yanchor="top"))
    return figure


def overview_png(summary, best, path):
    figure, (left, middle, right) = plt.subplots(1, 3, figsize=(17.5, 5),
                                                gridspec_kw=dict(width_ratios=[1, 1.0, 1]))
    block = summary[summary.jitter_px == 16].sort_values("kernel_px")
    left.errorbar(block.kernel_px, block.median_distance,
                  yerr=[block.median_distance - block.q05_distance, block.q95_distance - block.median_distance],
                  color=RAMP[2], marker="o", ms=4, lw=1.8, elinewidth=1)
    peak = best[best.jitter_px == 16].iloc[0]
    left.plot(peak.matching_kernel_px, peak.median_distance, "*", color=MARK, ms=15, zorder=3)
    left.set_title("Test 1: jitter range 16 px")
    for colour, (jitter, block) in zip(RAMP, summary.groupby("jitter_px")):
        block = block[block.median_distance > 0].sort_values("kernel_px")
        middle.plot(block.kernel_px, block.median_distance, color=colour, marker="o", ms=3.5, lw=1.8,
                    label=f"{jitter:g} px")
    middle.plot(best.matching_kernel_px, best.median_distance, "*", color=MARK, ms=13, zorder=3,
                label="Matching kernel size")
    middle.set_yscale("log")
    middle.set_title("Test 2: all jitter ranges")
    middle.legend(title="Jitter range", fontsize=8, title_fontsize=8, loc="upper left",
                  bbox_to_anchor=(1.0, 1.0))
    for axis in (left, middle):
        axis.set_xscale("log")
        axis.set_xticks([1, 3, 7, 15, 30, 75, 150, 300], ["1", "3", "7", "15", "30", "75", "150", "300"])
        axis.set_xlabel("Kernel size (px)")
        axis.set_ylabel("MMD distance")
    right.plot(best.jitter_px, best.matching_kernel_px, "*-", color=MARK, ms=13, lw=1.8)
    for jitter, kernel in zip(best.jitter_px, best.matching_kernel_px):
        right.annotate(f"{kernel:g}", (jitter, kernel), xytext=(0, 10), textcoords="offset points", ha="center")
    right.set_xscale("log")
    right.set_yscale("log")
    right.set_xticks(list(best.jitter_px), [f"{j:g}" for j in best.jitter_px])
    right.set_yticks([5, 7, 10, 15, 20, 30, 50, 75], ["5", "7", "10", "15", "20", "30", "50", "75"])
    right.set_xlabel("Jitter range (px)")
    right.set_ylabel("Matching kernel size (px)")
    right.set_title("Test 2: matching kernel size")
    for axis in (left, middle, right):
        axis.minorticks_off()
        axis.grid(color="#e5e5e5", lw=0.6)
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle("F1, 392 windows, unbiased perturbation MMD, median over windows")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    run_dir = parser.parse_args().run_dir
    summary = pd.read_csv(run_dir / "summary.csv")
    best = pd.read_csv(run_dir / "matching_kernel_size.csv")
    out = run_dir / "figures"
    out.mkdir(exist_ok=True)
    figures = {"test1": test1(summary, best)}
    if best.jitter_px.nunique() > 1:
        overview_png(summary, best, out / "overview.png")
        figures["test2"] = test2(summary, best)
    for name, figure in figures.items():
        figure.write_html(out / f"{name}.html", include_plotlyjs=True)
        print(f"Wrote {out / name}.html")


if __name__ == "__main__":
    main()
