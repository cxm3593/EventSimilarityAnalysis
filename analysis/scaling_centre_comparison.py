"""Compare the scaling results made with the wrong disk centre against the corrected ones.

Old results are in the archive, new ones in the runs of 23 December 2026 (docs/known-issues.md,
issue 2). Values are the ones the paper plots: SWD and Chamfer are the mean over windows, MMD is
sqrt(max(mean signed MMD^2, 0)) of the unbiased perturbation MMD.

    python analysis/scaling_centre_comparison.py

Writes old_vs_new.csv, old_vs_new.png and run_config.yaml to
output/perturbation/scaling_old_vs_new_centre/.
"""

import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from analysis.unbiased_perturbation_mmd_figures import (  # noqa: E402
    FREQUENCY_COLOURS, MMD_METRICS, SCALING_MMD_RUN, SCALING_RUN, TRIALS)

ARCHIVE = REPO.parent / "EventSimilarityAnalysis_archive/scaling_wrong_centre_20261223/output/perturbation"
OLD_RUN = ARCHIVE / "spatial_20260922_181016_100519"
OLD_MMD_RUN = ARCHIVE / "unbiased_perturbation_mmd_20261116_191351"
OUTPUT = REPO / "output/perturbation/scaling_old_vs_new_centre"
METRICS = {"mmd_rbf03": "MMD, 3 px", "mmd_rbf15": "MMD, 15 px", "mmd_rbf75": "MMD, 75 px",
           "swd": "SWD", "chamfer": "Chamfer"}
WINDOW = ["window_index", "window_start_us", "magnitude", "metric", "n_events_a", "n_events_b"]


def windows(run: Path, mmd_run: Path, trial: str) -> pd.DataFrame:
    other = pd.read_csv(run / trial / "spatial_scaling/results.csv")
    mmd = pd.read_csv(mmd_run / "unbiased" / trial / "spatial_scaling/results.csv")
    frame = pd.concat([other[~other.metric.isin(MMD_METRICS)], mmd], ignore_index=True)
    if not frame.status.eq("ok").all():
        raise ValueError(f"Invalid comparisons in {run.name}, {trial}")
    return frame.sort_values(WINDOW[:4]).reset_index(drop=True)


def plotted_value(frame: pd.DataFrame) -> pd.Series:
    groups = frame.groupby(["metric", "magnitude"])
    value = groups.distance.mean()
    mmd = value.index.get_level_values("metric").isin(MMD_METRICS)
    return value.where(~mmd, np.sqrt(np.maximum(groups.distance_squared.mean(), 0.0)))


def main():
    parts = []
    for trial in TRIALS:
        old, new = windows(OLD_RUN, OLD_MMD_RUN, trial), windows(SCALING_RUN, SCALING_MMD_RUN, trial)
        pd.testing.assert_frame_equal(old[WINDOW], new[WINDOW])  # same windows, factors and events
        parts.append(pd.DataFrame({"old": plotted_value(old), "new": plotted_value(new)})
                     .reset_index().assign(recording="F" + trial[-1]))
    table = pd.concat(parts, ignore_index=True)
    table["change"] = table.new - table.old
    table["change_pct"] = np.where(table.old > 0, 100 * table.change / table.old.where(table.old > 0), np.nan)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    table[["recording", "metric", "magnitude", "old", "new", "change", "change_pct"]].to_csv(
        OUTPUT / "old_vs_new.csv", index=False)

    figure, axes = plt.subplots(1, 5, figsize=(17, 3.8), constrained_layout=True)
    for axis, (metric, label) in zip(axes, METRICS.items()):
        for recording, colour in FREQUENCY_COLOURS.items():
            block = table[(table.metric == metric) & (table.recording == recording)]
            axis.plot(block.magnitude, block.old, color=colour, linestyle=":", linewidth=1.4)
            axis.plot(block.magnitude, block.new, color=colour, linewidth=1.6, label=recording)
        axis.set(title=label, xlabel="Scale factor", ylim=(0, None))
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Distance")
    axes[0].plot([], [], color="0.3", linestyle=":", label="old centre")
    axes[0].plot([], [], color="0.3", label="corrected centre")
    axes[0].legend(fontsize=8, frameon=False)
    figure.savefig(OUTPUT / "old_vs_new.png", dpi=150)
    (OUTPUT / "run_config.yaml").write_text(yaml.safe_dump({
        "script": "analysis/scaling_centre_comparison.py",
        "created": datetime.now().isoformat(timespec="seconds"),
        "old": [str(OLD_RUN), str(OLD_MMD_RUN)], "new": [str(SCALING_RUN), str(SCALING_MMD_RUN)],
        "values": "SWD, Chamfer: mean over windows; MMD: sqrt(max(mean signed unbiased perturbation MMD^2, 0))",
    }, sort_keys=False), encoding="utf-8")

    pd.set_option("display.width", 200)
    for metric, label in METRICS.items():
        block = table[table.metric == metric]
        print(f"\n{label}: old -> new")
        print(block.assign(text=[f"{a:.4g} -> {b:.4g}" for a, b in zip(block.old, block.new)])
              .pivot(index="magnitude", columns="recording", values="text").to_string())
        print("change in %, smallest to largest:", block.change_pct.min().round(2), block.change_pct.max().round(2))


if __name__ == "__main__":
    main()
