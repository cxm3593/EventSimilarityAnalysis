"""The simulated and the real window must come from the same moment, in every turn."""
import numpy as np
import pandas as pd
import pytest

from experiments import sim_to_real_distance as study
from experiments.common import METRIC_KEYS, Trial, build_metrics, load_config, measure

SCALES = {"x": 1, "y": 1, "t": 42}


class MemoryStream:
    """A recording held in memory that remembers which windows were read."""

    def __init__(self, times):
        self.t = np.asarray(times, dtype=np.int64)
        self.t_start, self.t_end = int(self.t[0]), int(self.t[-1])
        self.events = np.zeros(len(times), dtype=[("x", "i4"), ("y", "i4"), ("p", "i1"), ("t", "i8")])
        self.events["t"] = self.t
        self.events["x"] = self.t // 250  # the turn number, so a wrong turn is visible
        self.reads = []

    def slice(self, start, end):
        self.reads.append((start, end))
        low, high = np.searchsorted(self.t, [start, end])
        return self.events[low:high]


class TurnGap:
    """A stand-in metric: how many turns apart the two windows are."""

    def compute(self, a, b):
        return float(abs(a[:, 0].mean() - b[:, 0].mean()))


class NoMMD:
    def within(self, points):
        return None


@pytest.fixture
def trial(tmp_path):
    return Trial("tiny", tmp_path, tmp_path / "r.h5", tmp_path / "s.h5", 250, "fixture", (4, 3))


@pytest.fixture
def run(trial, tmp_path, monkeypatch):
    monkeypatch.setattr(study, "measure_all",
                        lambda a, b, *_: {"mmd_rbf75": (TurnGap().compute(a, b), 0.0)})
    real, sims = MemoryStream(np.arange(1001)), {"v2e": MemoryStream(np.arange(1001))}
    windows = study.plan_windows(trial, real, sims, 50, 3)
    results = study.compare(trial, real, sims, windows, 50, {"mmd_rbf75": None},
                            NoMMD(), SCALES, tmp_path / "results.csv")
    return real, sims, windows, results


def test_every_turn_is_compared_with_the_same_turn(run):
    real, sims, windows, results = run
    assert sorted(results.turn.unique()) == [0, 1, 2, 3]
    assert real.reads == sims["v2e"].reads
    assert (results.distance == 0).all()


def test_window_positions_repeat_in_every_turn(run):
    _, _, windows, _ = run
    offsets = windows.window_start_us - windows.turn * 250
    assert offsets.groupby(windows.turn).apply(list).map(tuple).nunique() == 1


def test_a_continued_run_measures_nothing_twice(run, trial, tmp_path):
    real, sims, windows, results = run
    real.reads.clear()
    again = study.compare(trial, real, sims, windows, 50, {"mmd_rbf75": None}, NoMMD(), SCALES,
                          tmp_path / "results.csv")
    assert real.reads == [] and len(again) == len(results)


def test_shared_mmd_equals_the_toolbox():
    config = load_config()
    config["mmd"].update(backend="numpy", chunk_size=64)
    config["sliced_wasserstein"].update(backend="numpy", n_projections=8)
    metrics = build_metrics(METRIC_KEYS, config)
    rng = np.random.default_rng(0)
    a, b = rng.uniform(0, 60, (150, 3)), rng.uniform(0, 70, (210, 3))
    mmd = study.SharedMMD(config["mmd"])
    shared = study.measure_all(a, b, metrics, mmd, mmd.within(a))
    for key, (metric, settings) in metrics.items():
        assert shared[key] == pytest.approx(measure(metric, settings, a, b), rel=1e-9, nan_ok=True)


def test_turn_distance_is_the_root_of_the_mean_signed_square():
    rows = pd.DataFrame({"trial": "tiny", "simulator": "v2e", "turn": 0,
                         "metric": ["mmd_rbf75"] * 2 + ["swd"] * 2,
                         "distance": [0.3, 0.0, 2.0, 4.0],
                         "distance_squared": [0.09, -0.01, np.nan, np.nan]})
    table = study.per_turn(rows).set_index("metric").turn_distance
    assert table["mmd_rbf75"] == pytest.approx(0.2)
    assert table["swd"] == pytest.approx(3.0)
