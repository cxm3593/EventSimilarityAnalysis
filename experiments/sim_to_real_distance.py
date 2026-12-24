"""Sim-to-real distance: each simulated window against the real window of the same moment.

Study 1, docs/sim-to-real-distance-study.md. It replaces the pairing of test4_synthetic.py,
where every simulated turn was compared with real turn 0 (docs/known-issues.md, issue 1).
Window positions, features and metrics are the same as there, so turn 0 must agree. Turn 0
of every recording is measured and checked first, and the run stops if one does not match.

    python experiments/sim_to_real_distance.py --turns 1      # short trial, turn 0 only
    python experiments/sim_to_real_distance.py                # every complete turn
    python experiments/sim_to_real_distance.py --run-dir output/simulator/sim_to_real_distance/<run>
"""

import argparse
from datetime import datetime
from pathlib import Path
import time

import numpy as np
import pandas as pd
import yaml

if __package__:
    from .common import (METRIC_KEYS, MIN_EVENTS, PROJECT_ROOT, ResultWriter, Stream, Trial, _git_commit,
                         build_metrics, load_config, measure, select_indices, to_points)
else:
    from common import (METRIC_KEYS, MIN_EVENTS, PROJECT_ROOT, ResultWriter, Stream, Trial, _git_commit,
                        build_metrics, load_config, measure, select_indices, to_points)

from event_analysis_toolbox import mmd as toolbox  # noqa: E402 - path set by common

TRIALS_DIR = r"C:/Users/cxm3593/Academic/Workspace/EventCamCalib/output/trials"
TRIAL_NAMES = [f"optical_chopper_data_f{i}" for i in range(1, 6)]
OUTPUT_DIR = PROJECT_ROOT / "output" / "simulator" / "sim_to_real_distance"
MMD_KERNELS = {"mmd_rbf03": 3, "mmd_rbf15": 15, "mmd_rbf75": 75}
OLD_RUN = PROJECT_ROOT / "output" / "simulator" / "comparison"
KEY = ["simulator", "turn", "window_index", "metric"]


def plan_windows(trial, real, simulators: dict, window_us: int, per_turn: int,
                 turns: int | None = None) -> pd.DataFrame:
    """Window start times, evenly spread over every turn that all streams cover."""
    end = min(stream.t_end for stream in [real, *simulators.values()])
    complete = int((end - real.t_start) // trial.rotation_period_us)
    turns = complete if turns is None else min(turns, complete)
    offsets = np.arange(0, trial.rotation_period_us, window_us)
    rows = []
    for turn in range(turns):
        begin, _ = trial.period_bounds(turn, real.t_start)
        for index in select_indices(len(offsets), per_turn):
            rows.append({"turn": turn, "window_index": int(index),
                         "window_start_us": int(begin + offsets[int(index)])})
    windows = pd.DataFrame(rows)
    if windows.empty or windows.window_start_us.max() + window_us > end:
        raise ValueError(f"{trial.name}: no complete turn, or a window leaves the recording")
    return windows


class SharedMMD:
    """The toolbox's unbiased MMD for all three kernels at once.

    The toolbox sums are used unchanged. Events are only paired once for the three kernels,
    and the real-real sum is reused for every simulator, so the values are identical.
    """

    def __init__(self, section: dict):
        kernels = [{"rbf_kernel_max_distance": size, "rbf_kernel_target_similarity": 0.5}
                   for size in MMD_KERNELS.values()]
        self.kernels = toolbox._resolve_mmd_kernels(kernels, None, None, None, None)
        self.backend = toolbox._resolve_backend(section["backend"])
        self.chunk = section["chunk_size"]

    def within(self, points):
        return toolbox._self_kernel_sums(points, self.chunk, self.kernels, False, self.backend,
                                         False, "")

    def squared(self, a, b, within_a) -> dict:
        n, m = len(a), len(b)
        cross = toolbox._kernel_sums(a, b, self.chunk, self.kernels, self.backend, False, "")
        return {key: aa / (n * (n - 1)) + bb / (m * (m - 1)) - 2 * ab / (n * m)
                for key, aa, bb, ab in zip(MMD_KERNELS, within_a, self.within(b), cross)}


def measure_all(real_points, points, metrics: dict, mmd: SharedMMD, within_real) -> dict:
    """{metric: (distance, squared distance)} for one pair of windows."""
    if min(len(real_points), len(points)) < MIN_EVENTS:
        return {key: (float("nan"), float("nan")) for key in metrics}
    squared = mmd.squared(real_points, points, within_real)
    return {key: (max(squared[key], 0.0) ** 0.5, squared[key]) if key in squared
            else measure(*metrics[key], real_points, points) for key in metrics}


def compare(trial, real, simulators: dict, windows: pd.DataFrame, window_us: int, metrics: dict,
            mmd: SharedMMD, feature_scales: dict, path: Path) -> pd.DataFrame:
    """Measure every window. Both sides are read at the same time; all events are kept."""
    with ResultWriter(path, key_fields=KEY, resume=True) as writer:
        for row in windows.itertuples():
            missing = [name for name in simulators if not all(
                writer.already_done(name, row.turn, row.window_index, key) for key in metrics)]
            if not missing:
                continue
            start = int(row.window_start_us)
            real_points = to_points(real.slice(start, start + window_us), start, feature_scales)
            within_real = mmd.within(real_points)
            for name in missing:
                stream = simulators[name]
                points = to_points(stream.slice(start, start + window_us), start, feature_scales)
                values = measure_all(real_points, points, metrics, mmd, within_real)
                for key, (value, squared) in values.items():
                    if writer.already_done(name, row.turn, row.window_index, key):
                        continue
                    writer.append({"trial": trial.name, "simulator": name, "turn": row.turn,
                                   "window_index": row.window_index, "metric": key,
                                   "real_start_us": start, "simulated_start_us": start,
                                   "n_events_real": len(real_points),
                                   "n_events_simulated": len(points),
                                   "distance": value, "distance_squared": squared})
            writer.flush()
    return pd.read_csv(path)


def per_turn(results: pd.DataFrame) -> pd.DataFrame:
    """One distance per turn: root of the mean signed squared MMD; plain mean otherwise."""
    table = (results.groupby(["trial", "simulator", "metric", "turn"], sort=False)
             .agg(windows=("distance", "count"), mean_distance=("distance", "mean"),
                  mean_distance_squared=("distance_squared", "mean")).reset_index())
    is_mmd = table.metric.str.startswith("mmd")
    table["turn_distance"] = np.where(is_mmd, np.sqrt(table.mean_distance_squared.clip(lower=0)),
                                      table.mean_distance)
    return table


def check_turn_0(results: pd.DataFrame, trial_name: str, old_root: Path = OLD_RUN) -> dict:
    """The old run paired turn 0 correctly, so its values must be reproduced."""
    paths = sorted((old_root / trial_name).glob("*/results.csv"))
    if not paths:
        return {"status": "skipped", "reason": "old run not found"}
    old = pd.read_csv(paths[-1]).query("period_index == 0 and source != 'real'")
    old = old[["source", "window_index", "metric", "window_start_us", "distance",
               "distance_squared", "n_events_a", "n_events_b"]].rename(columns={"source": "simulator"})
    new = results[results.turn == 0]
    both = new.merge(old, on=["simulator", "window_index", "metric"], suffixes=("", "_old"))
    close = np.isclose(both.distance, both.distance_old, rtol=1e-4, atol=1e-6, equal_nan=True)
    same_input = ((both.real_start_us == both.window_start_us)
                  & (both.n_events_real == both.n_events_a)
                  & (both.n_events_simulated == both.n_events_b))
    complete = len(both) == len(new) == len(old)
    return {"status": "match" if complete and close.all() and same_input.all() else "MISMATCH",
            "compared": int(len(both)), "old_rows": int(len(old)),
            "different_values": int((~close).sum()), "different_inputs": int((~same_input).sum()),
            "largest_difference": float((both.distance - both.distance_old).abs().max())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", nargs="+", default=TRIAL_NAMES)
    parser.add_argument("--trials-dir", default=TRIALS_DIR)
    parser.add_argument("--window-us", type=int, default=5000)
    parser.add_argument("--windows-per-turn", type=int, default=40)
    parser.add_argument("--turns", type=int, default=None, help="limit the turns, for a trial")
    parser.add_argument("--run-dir", type=Path, default=None, help="continue this run")
    args = parser.parse_args(argv)

    label = "all_turns" if args.turns is None else f"first_{args.turns}_turns"
    run_dir = args.run_dir or OUTPUT_DIR / f"{label}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True, exist_ok=True)
    config = load_config()
    metrics = build_metrics(METRIC_KEYS, config)
    record = {"experiment": "sim_to_real_distance", "script": "experiments/sim_to_real_distance.py",
              "started_at": datetime.now().isoformat(timespec="seconds"),
              "git_commit": _git_commit(),
              "pairing": "simulated window against the real window with the same start time",
              "sampling": "all events kept",
              "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "feature_scales": config["feature_scales"],
              "metric_settings": {key: settings for key, (_, settings) in metrics.items()},
              "trials": {}}
    record_path = run_dir / "run_config.yaml"

    mmd = SharedMMD(config["mmd"])
    for turns in dict.fromkeys([1, args.turns]):  # turn 0 everywhere first, then the rest
        tables = []
        for name in args.trials:
            results, entry = run_recording(name, turns, args, config, metrics, mmd, run_dir)
            record["trials"][name] = entry
            record["finished_at"] = datetime.now().isoformat(timespec="seconds")
            record_path.write_text(yaml.safe_dump(record, sort_keys=False), encoding="utf-8")
            tables.append(per_turn(results))
            print(f"{datetime.now():%H:%M:%S} {name} | turns {entry['turns']} | seconds "
                  f"{entry['wall_seconds']} | complete {entry['all_values_present']} | turn 0: "
                  f"{entry['turn_0_equals_old_run']}", flush=True)
            if not entry["all_values_present"] or entry["turn_0_equals_old_run"]["status"] == "MISMATCH":
                raise SystemExit(f"STOPPED: {name} failed a check")
        pd.concat(tables, ignore_index=True).to_csv(run_dir / "per_turn.csv", index=False)
    print("COMPLETED:", run_dir)


def run_recording(name, turns, args, config, metrics, mmd, run_dir):
    """Measure one recording, continuing from what is already saved, and check it."""
    trial = Trial.load(args.trials_dir, name)
    paths = {"v2e": trial.v2e_path, "v2ce": trial.directory / "final_masked_v2ce.h5"}
    real = Stream(trial.real_path, "real")
    simulators = {key: Stream(path, key) for key, path in paths.items()}
    try:
        windows = plan_windows(trial, real, simulators, args.window_us, args.windows_per_turn, turns)
        (run_dir / name).mkdir(exist_ok=True)
        began = time.perf_counter()
        results = compare(trial, real, simulators, windows, args.window_us, metrics, mmd,
                          config["feature_scales"], run_dir / name / "results.csv")
    finally:
        for stream in [real, *simulators.values()]:
            stream.close()
    unique = not results.duplicated(KEY).any()
    return results, {
        "real_path": str(trial.real_path),
        "simulator_paths": {key: str(path) for key, path in paths.items()},
        "rotation_period_us": trial.rotation_period_us,
        "rotation_period_source": trial.rotation_period_source,
        "turns": int(windows.turn.nunique()), "windows": len(windows),
        "wall_seconds": round(time.perf_counter() - began, 1),
        "all_values_present": bool(unique and len(results) == len(windows) * len(paths) * len(metrics)
                                   and np.isfinite(results.distance).all()),
        "turn_0_equals_old_run": check_turn_0(results, name)}


if __name__ == "__main__":
    main()
