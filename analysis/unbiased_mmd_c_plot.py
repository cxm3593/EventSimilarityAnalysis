"""Plot the standard against the matched-pair-corrected MMD from unbiased_mmd_c.py.

Top row: signed, unclamped MMD^2. Bottom row: the distance as the paper reports it,
sqrt(max(MMD^2, 0)). Each point is the median over windows, and vertical lines span
the 5th to 95th percentiles of the per-window values. Writes comparison.html into the
run directory it reads.

    python analysis/unbiased_mmd_c_plot.py output/perturbation/checks/unbiased_mmd_c/<trial>/<run_id>
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

KERNELS = [("mmd_rbf03", "MMD, 3-pixel kernel"), ("mmd_rbf15", "MMD, 15-pixel kernel"),
           ("mmd_rbf75", "MMD, 75-pixel kernel")]
SERIES = [("standard", "Standard (all cross pairs, as in the original run)", "#2a78d6", -1.2),
          ("corrected", "Corrected (matched pairs left out of C)", "#eb6834", 1.2)]
INK, MUTED, GRID, AXIS = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7"


def band(values: pd.Series) -> pd.Series:
    return pd.Series({"median": values.median(), "q05": values.quantile(0.05),
                      "q95": values.quantile(0.95)})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    results = pd.read_csv(args.run_dir / "results.csv")
    trial = args.run_dir.parent.name.replace("optical_chopper_data_", "").upper()
    results["percent"] = results.retained_fraction * 100

    fig = make_subplots(rows=2, cols=3, shared_xaxes=True, vertical_spacing=0.12,
                        horizontal_spacing=0.07,
                        subplot_titles=[label for _, label in KERNELS] + ["", "", ""])
    for col, (metric, _) in enumerate(KERNELS, 1):
        data = results[results.metric == metric]
        for name, label, colour, shift in SERIES:
            signed = data[f"mmd2_{name}"] * 1e6
            clamped = np.sqrt(np.maximum(data[f"mmd2_{name}"], 0.0))
            for row, values, unit in ((1, signed, "MMD² ×10⁻⁶"), (2, clamped, "distance")):
                stats = values.groupby(data.percent).apply(band).unstack().sort_index()
                x = stats.index + shift
                fig.add_trace(go.Scatter(
                    x=x, y=stats["median"], mode="lines+markers", name=label,
                    legendgroup=name, showlegend=(row == 1 and col == 1),
                    line=dict(color=colour, width=2), marker=dict(size=8, color=colour,
                                                                    line=dict(color="#fcfcfb", width=2)),
                    error_y=dict(type="data", symmetric=False, thickness=1.5, width=0, color=colour,
                                 array=stats.q95 - stats["median"],
                                 arrayminus=stats["median"] - stats.q05),
                    customdata=np.c_[stats.index, stats.q05, stats.q95],
                    hovertemplate=(f"<b>{label.split(' (')[0]}</b><br>%{{customdata[0]:.0f}}% retained"
                                   f"<br>median {unit} %{{y:.4g}}"
                                   "<br>5th–95th %{customdata[1]:.4g} to %{customdata[2]:.4g}<extra></extra>"),
                ), row=row, col=col)
            fig.add_hline(y=0, line=dict(color=AXIS, width=1), row=row, col=col)

    fig.update_xaxes(autorange="reversed", tickvals=[100, 90, 75, 50, 25], ticksuffix="%",
                     gridcolor=GRID, linecolor=AXIS, tickfont=dict(color=MUTED), zeroline=False)
    fig.update_xaxes(title_text="Reference events retained", title_font=dict(color=MUTED), row=2)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, tickfont=dict(color=MUTED), zeroline=False)
    fig.update_yaxes(title_text="Signed MMD² (×10⁻⁶)", title_font=dict(color=MUTED), row=1, col=1)
    fig.update_yaxes(title_text="Distance, √max(MMD², 0)", title_font=dict(color=MUTED), row=2, col=1)
    fig.update_annotations(font=dict(color=INK, size=14))
    n_windows = results.window_index.nunique()
    fig.update_layout(
        title=dict(text=(f"{trial} subsampling: standard vs corrected unbiased MMD"
                         f"<br><sup>Median over {n_windows} windows of the first rotation; "
                         "vertical lines span the 5th to 95th percentiles of the per-window values</sup>"),
                   font=dict(color=INK)),
        template="plotly_white", paper_bgcolor="#fcfcfb", plot_bgcolor="#fcfcfb",
        font=dict(family="system-ui, sans-serif", color=INK), hovermode="closest",
        legend=dict(orientation="h", x=0, y=-0.12, yanchor="top", font=dict(color=INK)),
        height=820, autosize=True, margin=dict(t=110, l=80, r=30, b=120),
    )
    out = args.run_dir / "comparison.html"
    fig.write_html(out, include_plotlyjs="cdn", default_width="100%", config={"responsive": True})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
