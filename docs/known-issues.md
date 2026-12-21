# Known issues

Problems found but not yet resolved. When one is resolved, note the date and the commit.

## 1. Simulated rotations 1 and 2 are compared with real rotation 0

**Status:** open. Found 21 December 2026. The corrected comparison has not been run.

**What happens.** The simulator comparison uses rotations 0, 1 and 2 of the simulated
events, but the real window always comes from rotation 0. Only rotation 0 is compared with
the real events from the same moment. Rotations 1 and 2 are compared with real events
recorded one and two turns earlier.

**Where.** `run_4a` in `experiments/test4_synthetic.py`. `base_start` is fixed to the
baseline rotation, while `start`, used for the simulated window, moves with the rotation.

**Why it matters.** The wheel's speed is not perfectly constant, so the real recording also
differs from one turn to the next. For rotations 1 and 2, the distance therefore includes
this drift as well as the simulator's own difference. The reported v2e and V2CE distances
average all three rotations.

**Evidence.** Mean SWD of v2e over the stored windows (40 per rotation, spread evenly over
the turn), from the runs of 26 August:

| | F1 | F2 | F3 | F4 | F5 |
|---|---|---|---|---|---|
| All three rotations | 14.0 | 15.9 | 14.6 | 15.7 | 18.7 |
| Rotation 0 only (same moment) | 12.6 | 12.8 | 14.2 | 15.8 | 18.9 |

In F1 and F2, where the real recording drifts most, v2e's distance also rises from rotation
0 to 2. In F3 to F5 it changes little.

**What it affects.**

- The simulator distances in `output/simulator/comparison/`, and the conversions computed
  from them in `output/simulator/analysis/unit_conversion/` and `unit_conversion_mean/`.
- The outline's claim that v2e's equivalent rotation changes little from F1 to F4. With
  rotation 0 only, the SWD distance increases with speed. The equivalent rotations have not
  been recomputed.
- The numbers in `docs/archive/simulator-section-update-report.md`, which is archived.

The perturbation study and the noise floor are not affected. They do not use simulated
events.

**Suggested fix.** Compare each simulated window with the real window from the same moment
in the same rotation, then recompute the distances and conversions. Keep the comparison of
real rotations with each other for the noise floor only.
