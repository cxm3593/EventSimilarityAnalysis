"""Copy the latest valid results into one folder, results/.

New runs write to output/ and stay there. results/ changes only when the new results are ready:
change the run's path here (or in the scripts named below), then run this script. It checks each
run, copies its result tables and figures, and writes a README and sources.yaml that name the run
behind every file. It replaces only the files and folders it makes.

    python analysis/collect_current_results.py

Perturbation runs are the ones named in analysis/unbiased_perturbation_mmd_figures.py, so the
figures and the collected tables always use the same data.
"""

import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from analysis.unbiased_perturbation_mmd_figures import (  # noqa: E402
    MMD_METRICS, MODIFIER_ORDER, SCALING_MMD_RUN, SCALING_RUN, SUITE_RUN, TEMPORAL_RUN, TRIALS,
    UPDATED_RUN, combined_summary, load_original_summary, load_rerun_summary, mmd_run)
from analysis.unbiased_perturbation_mmd_mean_figures import mmd_mean_distance  # noqa: E402
from experiments.common import Trial  # noqa: E402
from experiments.perturbation import TRIALS_DIR  # noqa: E402

OUTPUT = REPO / "output"
RESULTS = REPO / "results"
MMD_RUN = OUTPUT / "perturbation/unbiased_perturbation_mmd_20261116_191351"
FLOOR_RUN = OUTPUT / "noise_floor/neighbouring_turns_20261002_175852"
SIMULATOR_RUN = OUTPUT / "simulator/sim_to_real_distance/all_turns_20261221_193303"
OTHER_RUN = {method: UPDATED_RUN for method in ("spatial_offset", "spatial_jitter")}
OTHER_RUN |= {method: SUITE_RUN for method in ("subsampling", "uniform_noise")}
OTHER_RUN |= {"temporal_offset": TEMPORAL_RUN, "spatial_scaling": SCALING_RUN}

README = """# Latest valid results

Built {date} by `analysis/collect_current_results.py`. Everything here is a copy. The full runs
are in `output/` and are named in `sources.yaml`.

New runs write to `output/`. When their results are ready, set their paths in the script and run it
to update this folder. Do not edit these files by hand.

| Folder | What it holds |
|---|---|
| `perturbation/summary.csv` | The values in the paper's perturbation figures: one row per recording, perturbation, magnitude and metric. `mean_distance` is the plotted value. |
| `perturbation/windows/` | The same results for every 5 ms window, one file per perturbation. |
| `perturbation/figures/` | The perturbation figures, made from these values. |
| `simulator_distance/` | Distance of v2e and V2CE from real events at the same moment (study 1), with its report. |
| `noise_floor/` | Distance between neighbouring real turns, for every turn. |

F1 to F5 are `optical_chopper_data_f1` to `_f5`. MMD in `perturbation/` is the unbiased
perturbation MMD. To average MMD over windows, average `distance_squared` first, then take
`sqrt(max(mean, 0))`.

## Not here

- **Conversion tables** (`output/simulator/analysis/unit_conversion*/`): their scaling column
  still uses the wrong disk centre (`docs/known-issues.md`, issue 2).
- **Old scaling results:** archived in
  `../EventSimilarityAnalysis_archive/scaling_wrong_centre_20261223/`.
- **Runs of August 2026 with 1 ms windows**, which this folder held before: archived in
  `../EventSimilarityAnalysis_archive/results_20260819_1ms_windows/`.
- **Smaller studies** (kernel size, kernel extent, SWD projection error, v2e timing, V2CE
  checks): see `docs/STUDY_INDEX.md`.
"""


def read(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def check_sources():
    """Stop if a run is unfinished or the scaling runs used another disk centre."""
    if read(FLOOR_RUN / "run_state.yaml") .get("checks_passed") is not True:
        raise ValueError(f"Not complete: {FLOOR_RUN}")
    if "COMPLETED" not in (SIMULATOR_RUN / "run.log").read_text(encoding="utf-8"):
        raise ValueError(f"Not complete: {SIMULATOR_RUN}")
    for run in (MMD_RUN, SCALING_MMD_RUN):
        if ", 0 failed" not in (run / "log.txt").read_text(encoding="utf-8"):
            raise ValueError(f"Not complete: {run}")
    for trial in TRIALS:
        centre = list(Trial.load(TRIALS_DIR, trial).ellipse_centre)
        used = [read(SCALING_RUN / trial / "spatial_scaling/run_config.yaml")["trial"]["ellipse_centre"]]
        used += [read(SCALING_MMD_RUN / name / trial / "spatial_scaling/run_config.yaml")["ellipse_centre"]
                 for name in ("standard", "unbiased")]
        if any(value != centre for value in used):
            raise ValueError(f"Scaling run used another disk centre: {trial}")


def window_results(method: str) -> pd.DataFrame:
    """Per-window rows: SWD and Chamfer from the original run, MMD from the unbiased run."""
    parts = []
    for trial in TRIALS:
        other = pd.read_csv(OTHER_RUN[method] / trial / method / "results.csv")
        mmd = pd.read_csv(mmd_run(MMD_RUN, method) / "unbiased" / trial / method / "results.csv")
        columns = [c for c in other.columns if c in mmd.columns]
        parts += [mmd[columns], other.loc[~other.metric.isin(MMD_METRICS), columns]]
    frame = pd.concat(parts, ignore_index=True)
    if frame.duplicated(["trial", "window_index", "magnitude", "metric"]).any():
        raise ValueError(f"Duplicate rows: {method}")
    return frame


def check_against_windows(summary: pd.DataFrame, frame: pd.DataFrame, method: str):
    """The summary must equal the mean of the collected windows."""
    keys = ["trial", "magnitude", "metric"]
    valid = frame[frame.status == "ok"].groupby(keys)
    means = valid.distance.mean()
    mmd = means.index.get_level_values("metric").isin(MMD_METRICS)
    squared = np.sqrt(np.maximum(valid.distance_squared.mean(), 0.0))
    expected = means.where(~mmd, squared)
    saved = summary[summary.perturbation == method].set_index(keys).mean_distance.sort_index()
    if not saved.index.equals(expected.index):
        raise ValueError(f"Summary and windows cover different conditions: {method}")
    np.testing.assert_allclose(saved, expected, rtol=1e-8, atol=1e-10)


def build(stage: Path):
    folder = stage / "perturbation"
    (folder / "windows").mkdir(parents=True)
    summary = mmd_mean_distance(combined_summary(load_original_summary(),
                                                 load_rerun_summary(MMD_RUN, "unbiased")))
    summary["source_run"] = summary.source_run.map(lambda p: Path(p).relative_to(REPO).as_posix())
    columns = ["trial", "perturbation", "magnitude", "metric", "mean_distance", "q05_distance",
               "q95_distance", "mean_distance_squared", "n_valid", "n_excluded", "source_run"]
    summary[columns].to_csv(folder / "summary.csv", index=False)
    for method in MODIFIER_ORDER:
        frame = window_results(method)
        check_against_windows(summary, frame, method)
        frame.to_csv(folder / "windows" / f"{method}.csv", index=False)
    subprocess.run([sys.executable, str(REPO / "analysis/unbiased_perturbation_mmd_mean_figures.py"),
                    str(MMD_RUN), "--output", str(folder / "figures")], check=True)

    for run, name, files in (
            (FLOOR_RUN, "noise_floor", ("summary.csv", "per_pair.csv")),
            (SIMULATOR_RUN, "simulator_distance",
             ("summary.csv", "per_turn.csv", "sim-to-real-distance-report.pdf"))):
        (stage / name / "windows").mkdir(parents=True)
        for file in files:
            shutil.copy2(run / file, stage / name / file)
        for trial in TRIALS:
            shutil.copy2(run / trial / "results.csv", stage / name / "windows" / f"{trial}.csv")

    def path(run):
        return run.relative_to(REPO).as_posix()
    (stage / "sources.yaml").write_text(yaml.safe_dump({
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "script": "analysis/collect_current_results.py",
        "perturbation": {method: {"mmd": path(mmd_run(MMD_RUN, method)) + "/unbiased",
                                  "swd_and_chamfer": path(OTHER_RUN[method])}
                         for method in MODIFIER_ORDER},
        "noise_floor": path(FLOOR_RUN), "simulator_distance": path(SIMULATOR_RUN),
    }, sort_keys=False), encoding="utf-8")
    (stage / "README.md").write_text(README.format(date=f"{datetime.now():%d %B %Y}"), encoding="utf-8")


def main():
    if RESULTS.exists() and any(RESULTS.iterdir()) and not (RESULTS / "sources.yaml").exists():
        raise SystemExit(f"{RESULTS} was not made by this script; nothing was changed")
    check_sources()
    stage, old = OUTPUT / "results_new", OUTPUT / "results_old"
    for folder in (stage, old):
        if folder.exists():
            shutil.rmtree(folder)  # left by an interrupted build of this script
    build(stage)
    RESULTS.mkdir(exist_ok=True)
    old.mkdir()
    for item in sorted(stage.iterdir()):
        target = RESULTS / item.name
        if target.exists():
            target.rename(old / item.name)
        # Copied, not renamed: Windows can refuse to rename a folder that was just written.
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)
    for folder in (stage, old):  # copies only; the runs are untouched
        shutil.rmtree(folder, ignore_errors=True)
    print(f"Wrote {RESULTS}")


if __name__ == "__main__":
    main()
