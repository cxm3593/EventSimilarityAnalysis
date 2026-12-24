"""Unit conversion with means over windows and the unbiased perturbation MMD.

Same conversion as unit_conversion.py (which is not changed), with two differences:

- Perturbation curves: the mean over windows. MMD from the unbiased perturbation MMD run,
  as sqrt(max(mean signed MMD^2, 0)); SWD as the plain mean, from the original runs.
- Distances to convert: the mean over windows. MMD as sqrt(max(mean signed MMD^2, 0)),
  SWD as the plain mean.

Sources converted: the 360-degree point of the temporal offset curve, real rotations 1-2
against rotation 0, the neighbouring-turn floor (every turn against the next), v2e and V2CE.

v2e and V2CE come from the December run, where every simulated window is compared with the
real window of the same moment. The August distances, which paired rotations 1 and 2 with
the wrong real rotation (docs/known-issues.md, issue 1), are put beside them.

The scaling column of the saved tables is provisional: its curve was scaled around the wrong centre
(issue 2). This script now reads the corrected scaling runs, so drop the provisional labels here
when the tables are rebuilt.

    python analysis/simulator_checks/unit_conversion_mean.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import RECORDINGS, SIMULATOR, start, trial_name  # noqa: E402
from unit_conversion import ANCHORS_DEG, METRICS, UNITS, invert, simulator_distances  # noqa: E402
from analysis.unbiased_perturbation_mmd_figures import (  # noqa: E402
    combined_summary, load_original_summary, load_rerun_summary)
from analysis.unbiased_perturbation_mmd_mean_figures import mmd_mean_distance  # noqa: E402

UNBIASED_RUN = ROOT / "output/perturbation/unbiased_perturbation_mmd_20261116_191351"
NOISE_FLOOR = ROOT / "output/noise_floor/neighbouring_turns_20261002_175852/summary.csv"
SAME_MOMENT_RUN = SIMULATOR / "sim_to_real_distance/all_turns_20261221_193303"
AUGUST = SIMULATOR / "analysis/unit_conversion_mean_august/conversions.csv"
PROVISIONAL = {"scale_pct": "scale_pct_provisional",
               "scale_pct_beyond_range": "scale_pct_provisional_beyond_range"}
OLD_CROSS = SIMULATOR / "analysis/unit_conversion/rotation_crosswalk.csv"


def mean_distance(values: pd.Series, metric: str) -> float:
    """Mean over windows: of the signed MMD^2 for MMD, then the square root; plain for SWD."""
    if metric.startswith("mmd"):
        return float(np.sqrt(max(values.mean(), 0.0)))
    return float(values.mean())


def source_windows() -> pd.DataFrame:
    """Per-window distances: v2e and V2CE of the same moment, and real rotations 1-2."""
    real = simulator_distances()
    frames = [real[real.source == "real"]]
    for recording in RECORDINGS:
        frame = pd.read_csv(SAME_MOMENT_RUN / trial_name(recording) / "results.csv")
        frames.append(frame.rename(columns={"simulator": "source"}).assign(recording=recording))
    columns = ["recording", "metric", "source", "distance", "distance_squared"]
    return pd.concat([frame[columns] for frame in frames], ignore_index=True)


def curve_for(curves, recording, metric, perturbation) -> pd.Series:
    _, transform, keep = UNITS[perturbation]
    block = curves[(curves.trial == trial_name(recording)) & (curves.metric == metric)
                   & (curves.perturbation == perturbation)]
    block = block[block.magnitude.map(keep)]
    return pd.Series(block.mean_distance.values,
                     index=block.magnitude.map(transform).values).sort_index()


def main():
    output = start("unit_conversion_mean", __file__, {
        "metrics": METRICS, "anchors_deg": ANCHORS_DEG, "summary": "mean over windows",
        "mmd_curves": f"{UNBIASED_RUN.name}/unbiased, sqrt(max(mean signed MMD^2, 0))",
        "swd_curves": "original perturbation runs, mean",
        "simulator_distances": str(SAME_MOMENT_RUN.relative_to(ROOT).as_posix()),
        "provisional": "scaling column, wrong centre (docs/known-issues.md, issue 2)",
        "noise_floor_whole_recording": str(NOISE_FLOOR.relative_to(ROOT).as_posix())})
    curves = mmd_mean_distance(combined_summary(load_original_summary(),
                                                load_rerun_summary(UNBIASED_RUN, "unbiased")))
    windows = source_windows()
    floor = pd.read_csv(NOISE_FLOOR)
    temporal = curves[curves.perturbation == "temporal_offset"]
    rows, cross = [], []
    for recording in RECORDINGS:
        for metric in METRICS:
            value_column = "distance_squared" if metric.startswith("mmd") else "distance"
            values = {}
            at_360 = temporal[(temporal.trial == trial_name(recording)) & (temporal.metric == metric)
                              & (temporal.magnitude == 360)].iloc[0]
            values["floor_360deg"] = (at_360.mean_distance, int(at_360.n_valid))
            f = floor[(floor.trial == trial_name(recording)) & (floor.metric == metric)].iloc[0]
            whole = (np.sqrt(max(f.mean_distance_squared, 0.0)) if metric.startswith("mmd")
                     else f.mean_distance)
            values["floor_whole_recording"] = (whole, int(f.n_valid))
            block = windows[(windows.recording == recording) & (windows.metric == metric)]
            for source, label in (("real", "floor_rotations_1_2"), ("v2e", "v2e"), ("v2ce", "v2ce")):
                d = block[block.source == source][value_column]
                values[label] = (mean_distance(d, metric), int(d.count()))
            for source, (distance, n) in values.items():
                row = {"recording": recording, "metric": metric, "source": source,
                       "mean_distance": distance, "n_windows": n}
                for perturbation, (label, _, _) in UNITS.items():
                    curve = curve_for(curves, recording, metric, perturbation)
                    row[label], row[f"{label}_beyond_range"] = invert(curve, distance)
                rows.append(row)
            rotation = temporal[(temporal.trial == trial_name(recording))
                                & (temporal.metric == metric)].set_index("magnitude").mean_distance
            for anchor in ANCHORS_DEG:
                row = {"recording": recording, "metric": metric, "rotation_deg": anchor,
                       "distance": rotation.loc[anchor]}
                for perturbation, (label, _, _) in UNITS.items():
                    if perturbation == "temporal_offset":
                        continue
                    curve = curve_for(curves, recording, metric, perturbation)
                    row[label], row[f"{label}_beyond_range"] = invert(curve, rotation.loc[anchor])
                cross.append(row)
    conversions, crosswalk = pd.DataFrame(rows), pd.DataFrame(cross)
    conversions.rename(columns=PROVISIONAL).to_csv(output / "conversions.csv", index=False)
    crosswalk.rename(columns=PROVISIONAL).to_csv(output / "rotation_crosswalk.csv", index=False)

    # August distances beside the December ones. Only v2e and V2CE can differ.
    old = pd.read_csv(AUGUST)
    keys = ["recording", "metric", "source"]
    labels = [label for label, _, _ in UNITS.values()]
    both = conversions[keys + ["mean_distance"] + labels].merge(
        old[keys + ["mean_distance"] + labels], on=keys, how="left", suffixes=("", "_old"))
    both.rename(columns=lambda c: c.replace("_old", "_august").replace("scale_pct", "scale_pct_provisional")
                ).to_csv(output / "august_vs_december.csv", index=False)
    old_cross = pd.read_csv(OLD_CROSS)
    both_cross = crosswalk.merge(old_cross, on=["recording", "metric", "rotation_deg"],
                                 suffixes=("", "_old"))
    both_cross.rename(columns=PROVISIONAL).to_csv(output / "crosswalk_old_vs_new.csv", index=False)

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    for metric in METRICS:
        print(f"\n=== {metric}: mean distance and equivalent magnitudes (August value in brackets) ===")
        block = both[both.metric == metric]
        table = pd.DataFrame({"recording": block.recording, "source": block.source})
        table["distance"] = [f"{a:.4g} ({b:.4g})" if pd.notna(b) else f"{a:.4g}"
                             for a, b in zip(block.mean_distance, block.mean_distance_old)]
        for label in labels:
            table[label] = [f"{a:.3g} ({b:.3g})" if pd.notna(b) else f"{a:.3g}"
                            for a, b in zip(block[label], block[f"{label}_old"])]
        print(table.rename(columns=PROVISIONAL).to_string(index=False))
    for metric in ("swd", "mmd_rbf75"):
        print(f"\n=== {metric}: what a rotation is worth (old median in brackets) ===")
        block = both_cross[both_cross.metric == metric]
        table = block[["recording", "rotation_deg"]].copy()
        for label in ["distance"] + [l for l in labels if l != "rotation_deg"]:
            table[label] = [f"{a:.3g} ({b:.3g})" for a, b in zip(block[label], block[f"{label}_old"])]
        print(table.rename(columns=PROVISIONAL).to_string(index=False))
    print("\nA value at the end of the tested range (25 px, 20 %, 16 px, 50 %, 45 deg) means the "
          "curve never reaches that distance (see the *_beyond_range columns).")
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()
