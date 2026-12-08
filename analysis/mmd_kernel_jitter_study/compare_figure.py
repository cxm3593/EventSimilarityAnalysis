"""Compare the matching kernel size across perturbations: jitter, translation and scaling.

Top row: median MMD distance against kernel size, one curve per magnitude, matching kernel
size starred. Bottom row: matching kernel size against magnitude. Writes a plotly HTML and
a static PNG with the same content.

    python analysis/mmd_kernel_jitter_study/compare_figure.py <jitter run> <translation run> <scaling run> <out dir>
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0a2a54"]
MARK = "#d1352b"
KERNEL_TICKS = [1, 3, 7, 15, 30, 75, 150, 300]
MATCH_TICKS = [5, 7, 10, 15, 20, 30, 50, 75, 100]
PANELS = [  # (title, magnitude label, unit, log magnitude axis)
    ("Jitter", "Jitter range (px)", "px", True),
    ("Translation", "Offset per axis (px)", "px", True),
    ("Scaling", "Scale factor", "", False),
]


def ramp(count):
    """One hue, light to dark, with as many steps as there are magnitudes."""
    if count <= len(RAMP):
        return RAMP[-count:]
    cmap = matplotlib.colormaps["Blues"]
    return [matplotlib.colors.to_hex(cmap(0.4 + 0.6 * i / (count - 1))) for i in range(count)]


def load(run_dir):
    summary = pd.read_csv(run_dir / "summary.csv").rename(columns={"jitter_px": "magnitude"})
    best = pd.read_csv(run_dir / "matching_kernel_size.csv").rename(columns={"jitter_px": "magnitude"})
    windows = int(summary.windows.max())
    return summary, best, windows


def label(value, unit):
    return f"{value:g} {unit}".strip()


def write_png(data, path):
    figure, axes = plt.subplots(2, 3, figsize=(17, 9), gridspec_kw=dict(height_ratios=[1.35, 1]))
    for col, ((title, mag_label, unit, log_mag), (summary, best, windows)) in enumerate(zip(PANELS, data)):
        top, bottom = axes[0, col], axes[1, col]
        groups = list(summary.groupby("magnitude"))
        colours = ramp(len(groups))
        for colour, (magnitude, block) in zip(colours, groups):
            block = block[block.median_distance > 0].sort_values("kernel_px")
            top.plot(block.kernel_px, block.median_distance, color=colour, marker="o", ms=3.5, lw=1.8,
                     label=label(magnitude, unit))
        top.plot(best.matching_kernel_px, best.median_distance,
                 "*", color=MARK, ms=13, zorder=3, label="Matching kernel size")
        top.set_xscale("log")
        top.set_yscale("log")
        top.xaxis.set_major_locator(FixedLocator(KERNEL_TICKS))
        top.set_xticklabels([str(t) for t in KERNEL_TICKS])
        top.set_xlabel("Kernel size (px)")
        top.set_ylabel("MMD distance (median)")
        top.set_title(f"{title} (F1, {windows} windows)")
        top.legend(fontsize=8, loc="lower center", ncol=2)

        bottom.plot(best.magnitude, best.matching_kernel_px, "*-", color=MARK, ms=13, lw=1.8)
        for magnitude, kernel in zip(best.magnitude, best.matching_kernel_px):
            bottom.annotate(f"{kernel:g}", (magnitude, kernel), xytext=(0, 9), textcoords="offset points",
                            ha="center")
        if log_mag:
            bottom.set_xscale("log")
        bottom.xaxis.set_major_locator(FixedLocator(list(best.magnitude)))
        bottom.set_xticklabels([f"{m:g}" for m in best.magnitude])
        bottom.set_yscale("log")
        bottom.set_ylim(5, 100)
        bottom.yaxis.set_major_locator(FixedLocator(MATCH_TICKS))
        bottom.set_yticklabels([str(t) for t in MATCH_TICKS])
        bottom.set_xlabel(mag_label)
        bottom.set_ylabel("Matching kernel size (px)")
        for axis in (top, bottom):
            axis.xaxis.set_minor_locator(NullLocator())
            if axis is bottom:
                axis.yaxis.set_minor_locator(NullLocator())
            axis.grid(color="#e5e5e5", lw=0.6)
            axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Matching kernel size by perturbation: unbiased perturbation MMD, median over windows")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def write_html(data, path):
    figure = make_subplots(rows=2, cols=3, row_heights=[0.58, 0.42], vertical_spacing=0.14,
                           horizontal_spacing=0.07,
                           subplot_titles=[f"{p[0]} (F1, {d[2]} windows)" for p, d in zip(PANELS, data)]
                           + ["", "", ""])
    for col, ((title, mag_label, unit, log_mag), (summary, best, windows)) in enumerate(zip(PANELS, data), 1):
        groups = list(summary.groupby("magnitude"))
        colours = ramp(len(groups))
        for colour, (magnitude, block) in zip(colours, groups):
            block = block[block.median_distance > 0].sort_values("kernel_px")
            figure.add_trace(go.Scatter(
                x=block.kernel_px, y=block.median_distance, mode="lines+markers", name=label(magnitude, unit),
                legendgroup=title, legendgrouptitle_text=title, line=dict(color=colour, width=2),
                marker=dict(size=5),
                hovertemplate=f"{title} {label(magnitude, unit)}<br>Kernel %{{x}} px<br>Median %{{y:.5f}}<extra></extra>"),
                row=1, col=col)
        figure.add_trace(go.Scatter(
            x=best.matching_kernel_px, y=best.median_distance, mode="markers", showlegend=False,
            marker=dict(size=12, color=MARK, symbol="star"), hoverinfo="skip"), row=1, col=col)
        figure.add_trace(go.Scatter(
            x=best.magnitude, y=best.matching_kernel_px, mode="lines+markers+text", showlegend=False,
            line=dict(color=MARK, width=2), marker=dict(size=12, symbol="star"),
            text=[f"{k:g}" for k in best.matching_kernel_px], textposition="top center",
            hovertemplate=f"{mag_label} %{{x}}<br>Matching kernel %{{y}} px<extra></extra>"), row=2, col=col)
        figure.update_xaxes(type="log", title="Kernel size (px)", tickvals=KERNEL_TICKS,
                            ticktext=[str(t) for t in KERNEL_TICKS], row=1, col=col)
        figure.update_yaxes(type="log", title="MMD distance (median)" if col == 1 else None, row=1, col=col)
        figure.update_xaxes(type="log" if log_mag else "linear", title=mag_label, tickvals=list(best.magnitude),
                            ticktext=[f"{m:g}" for m in best.magnitude], row=2, col=col)
        figure.update_yaxes(type="log", range=[0.69, 2.0], tickvals=MATCH_TICKS, ticktext=[str(t) for t in MATCH_TICKS],
                            title="Matching kernel size (px)" if col == 1 else None, row=2, col=col)
    figure.update_layout(
        title="Matching kernel size by perturbation<br><sup>F1; unbiased perturbation MMD; median over windows; "
              "star: kernel size with the largest median distance</sup>",
        template="plotly_white", width=1500, height=900, margin=dict(t=110, r=170),
        legend=dict(groupclick="toggleitem", tracegroupgap=14, x=1.02, xanchor="left", y=1, yanchor="top"))
    figure.write_html(path, include_plotlyjs=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("jitter_run", type=Path)
    parser.add_argument("translation_run", type=Path)
    parser.add_argument("scaling_run", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = [load(run) for run in (args.jitter_run, args.translation_run, args.scaling_run)]
    write_png(data, args.out_dir / "perturbation_comparison.png")
    write_html(data, args.out_dir / "perturbation_comparison.html")
    print(f"Wrote {args.out_dir / 'perturbation_comparison.png'} and .html")


if __name__ == "__main__":
    main()
