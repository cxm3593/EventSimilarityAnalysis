"""Tables and plots for docs/sim-to-real-distance-report.md (study 1). Reads stored results only.

D is the average simulated-to-real distance: how different the simulator is from real. N is the
neighbouring-turn floor (study 2), the average real-to-real distance. It is a reference for D,
not a threshold.

    python experiments/sim_to_real_report.py output/simulator/sim_to_real_distance/<run>
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FLOOR = ROOT / "output" / "noise_floor" / "neighbouring_turns_20261002_175852" / "per_pair.csv"
OLD_RUN = ROOT / "output" / "simulator" / "comparison"
FIGURES = ROOT / "docs" / "sim-to-real-distance-figures"
SPEEDS = [f"F{i}" for i in range(1, 6)]
NAMES = {"v2e": "v2e", "v2ce": "V2CE"}
COLORS = {"v2e": "#2a78d6", "v2ce": "#eb6834"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def speed(trial: pd.Series) -> pd.Series:
    return trial.str[-2:].str.upper()


def averaged(table: pd.DataFrame, metric: str) -> pd.Series:
    """The values to average: signed squared distances for MMD, plain distances otherwise."""
    return table.mean_distance_squared if metric.startswith("mmd") else table.mean_distance


def back(value: float, metric: str) -> float:
    return float(np.sqrt(max(value, 0.0))) if metric.startswith("mmd") else float(value)


def summarise(turns: pd.DataFrame, floor: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (metric, name), pairs in floor.groupby(["metric", "speed"]):
        values = averaged(pairs, metric)
        row = {"metric": metric, "speed": name, "N": back(values.mean(), metric),
               "N_sd_over_pairs": values.map(lambda v: back(v, metric)).std(), "pairs": len(pairs)}
        for simulator in NAMES:
            own = turns[(turns.metric == metric) & (turns.speed == name) & (turns.simulator == simulator)]
            row |= {f"{simulator}_D": back(averaged(own, metric).mean(), metric),
                    f"{simulator}_sd_over_turns": own.turn_distance.std(), "turns": len(own)}
        rows.append(row)
    return pd.DataFrame(rows)


def old_and_new(turns: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Distances of turns 0 to 2 with the old and the corrected pairing."""
    old = pd.concat(pd.read_csv(path) for path in sorted(OLD_RUN.glob("*/*/results.csv")))
    old = old[(old.source != "real") & (old.metric == metric)].assign(speed=lambda t: speed(t.trial))
    old = (old.groupby(["speed", "source", "period_index"])
           .agg(mean_distance=("distance", "mean"), mean_distance_squared=("distance_squared", "mean"))
           .rename_axis(["speed", "simulator", "turn"]))
    new = turns[turns.metric == metric].set_index(["speed", "simulator", "turn"])
    return pd.DataFrame({"old": averaged(old, metric).map(lambda v: back(v, metric)),
                         "new": new.turn_distance}).dropna().reset_index()


def style(axis):
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#c3c2b7")
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, length=0)
    axis.set_ylim(bottom=0)


def plot_distances(summary: pd.DataFrame, path: Path):
    data = summary[summary.metric == "mmd_rbf75"].set_index("speed").loc[SPEEDS]
    x = np.arange(len(SPEEDS))
    figure, axis = plt.subplots(figsize=(8, 4.8))
    series = [("V2CE to real, D", "V2CE", data.v2ce_D, data.v2ce_sd_over_turns, COLORS["v2ce"], "o", "-"),
              ("v2e to real, D", "v2e", data.v2e_D, data.v2e_sd_over_turns, COLORS["v2e"], "o", "-"),
              ("Real to real, N (reference)", "Real", data.N, data.N_sd_over_pairs, "#898781", "s", "--")]
    for label, name, values, spread, color, marker, line in series:
        axis.errorbar(x, values, yerr=spread, color=color, linewidth=2, linestyle=line, marker=marker,
                      markersize=8, capsize=4, markeredgecolor="white", label=label)
        axis.annotate(name, (x[-1], values.iloc[-1]), xytext=(14, 0), textcoords="offset points",
                      va="center", color=INK)
    axis.set_xticks(x, SPEEDS)
    axis.set_xlim(-0.5, 4.75)
    axis.set_xlabel("Recording, slowest to fastest", color=MUTED)
    axis.set_ylabel("MMD, 75 px kernel", color=MUTED)
    style(axis)
    axis.set_ylim(0, 0.215)
    figure.legend(*axis.get_legend_handles_labels(), loc="upper center", ncols=3, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_pairing(table: pd.DataFrame, path: Path):
    figure, axes = plt.subplots(1, 5, figsize=(10, 3.6), sharey=True)
    for axis, name in zip(axes, SPEEDS):
        own = table[(table.speed == name) & (table.simulator == "v2e")]
        axis.plot(own.turn, own.old, color="#898781", linewidth=2, linestyle="--", marker="s",
                  markersize=8, markeredgecolor="white", label="Old: always against real turn 0")
        axis.plot(own.turn, own.new, color=COLORS["v2e"], linewidth=2, marker="o", markersize=8,
                  markeredgecolor="white", label="New: against the same real turn")
        axis.set_title(name, color=INK)
        axis.set_xticks([0, 1, 2])
        axis.set_xlim(-0.3, 2.3)
        style(axis)
    axes[0].set_ylim(0, 0.14)
    axes[0].set_ylabel("v2e distance (MMD, 75 px)", color=MUTED)
    axes[2].set_xlabel("Turn", color=MUTED)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncols=2, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    run_dir = parser.parse_args().run_dir
    turns = pd.read_csv(run_dir / "per_turn.csv").assign(speed=lambda t: speed(t.trial))
    floor = pd.read_csv(FLOOR).assign(speed=lambda t: speed(t.trial))
    summary = summarise(turns, floor)
    pairing = old_and_new(turns, "mmd_rbf75")
    summary.to_csv(run_dir / "summary.csv", index=False)
    pairing.to_csv(run_dir / "old_and_new_pairing.csv", index=False)
    FIGURES.mkdir(exist_ok=True)
    plot_distances(summary, FIGURES / "distance_by_speed.png")
    plot_pairing(pairing, FIGURES / "old_and_new_pairing.png")
    print(summary.round(4).to_string(), "\n", pairing.round(4).to_string())
    print(pairing.groupby(["simulator", "speed"])[["old", "new"]].agg(
        lambda v: np.sqrt((v ** 2).mean())).round(4).to_string())


if __name__ == "__main__":
    main()
