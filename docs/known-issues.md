# Known issues

Problems found but not yet resolved. When one is resolved, note the date and the commit.

## 1. Simulated rotations 1 and 2 are compared with real rotation 0

**Status:** partly resolved. Found 21 December 2026. The corrected comparison was run on 22
December 2026 ([report](sim-to-real-distance-report.md)), and the conversion table in
`output/simulator/analysis/unit_conversion_mean/` uses it since 23 December. Still open: the
outline text, the older median table and figure page (`unit_conversion/`, `figures/`), and
`test4_synthetic.py`, which still has the old pairing.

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
  from them in `output/simulator/analysis/unit_conversion/` and `unit_conversion_mean_august/`.
- The outline's claim that v2e's equivalent rotation changes little from F1 to F4. With
  the corrected distances it rises at every step: 3.1, 3.4, 4.2, 4.9 and 6.3 degrees for F1
  to F5 (MMD, 75 px).
- The numbers in `docs/archive/simulator-section-update-report.md`, which is archived.

The perturbation study and the noise floor are not affected. They do not use simulated
events.

**Suggested fix.** Compare each simulated window with the real window from the same moment
in the same rotation, then recompute the distances and conversions. Keep the comparison of
real rotations with each other for the noise floor only.

## 2. Spatial scaling uses the wrong centre

**Status:** partly resolved. Found and fixed on 23 December 2026, and the scaling test was rerun the
same day. The paper's scaling figure was replaced on 24 December. Still open: two statements in the
paper, the combined figure in the outline, and the scaling column of the conversion tables. First noted in the [Codex discussion](../discussion/01-project-review.md).

**What happened.** The scaling perturbation should scale events around the centre of the chopper
disk. It used a point 20 to 22 px away from it, in all five recordings.

**Where.** `Trial.load` in `experiments/common.py` read `real_ellipse` from the calibration
record. That is the disk's centre before the real events were moved into v2e's frame. The final
events need `v2e_ellipse`, which is also the centre of their mask (`mask_ellipse`). In F1 the two centres are (470.6, 375.7) and (492.5, 379.8).

**How it happened.** The calibration record holds both centres, and "real" looks like the right
one for real events. The test specification only says "the ellipse centre". The unit test uses a
made-up centre, so it checked the scaling formula but not whether the centre fits the data. The
V2CE code, added in the same commit (`88187fd`, 1 September), uses the correct one.

**How much it changed.** Scaling around the wrong point also shifted all events, by 4.1 to 4.5 px
at a factor of 1.20. Corrected values against the old ones, over all factors and recordings:

| Metric | Change |
|---|---|
| SWD | 0.1 to 0.2% higher |
| MMD, 75 px | 0.6 to 0.9% higher |
| MMD, 15 px | 2.0 to 3.7% lower |
| MMD, 3 px | 12 to 17% lower for factors at least 0.04 away from 1. At 1.02 it is now zero in every recording, and at 0.98 in F2, F4 and F5 |
| Chamfer | from 3.7% lower to 0.6% higher |

Full table and figure: `output/perturbation/scaling_old_vs_new_centre/`.

**What it affects.**

- **Paper:** the scaling figure (replaced), and two statements in Spatial Translation and Scaling: that the
  3 px kernel responds at 0.98 and 1.02, and that F1 is 28 to 40% higher than F5 in Chamfer (now 27
  to 40%). The other scaling statements still hold. The place is marked in
  `paper/sections/evaluation.tex`.
- **Outline:** `paper/Images/Perturbation_figure_all.png` still shows the old scaling results in one
  row. Only `paper/outline.tex` uses it.
- **Conversion tables:** the saved scaling column still uses the old results. The table scripts now
  read the corrected ones.
- **F1 kernel study:** its scaling part was archived and not rerun.
- **August test 3 scaling,** which is archived, and `notebook/periodic_analysis.ipynb`, which is not
  in use.

**What was done.** `Trial.load` reads the centre of the final events' mask, and a test checks it on
the five recordings. The new results are in `output/perturbation/scaling_20261223_192609_516894/`
(SWD and Chamfer) and `unbiased_perturbation_mmd_scaling_20261223_193447/` (MMD). The old ones were
moved to `../EventSimilarityAnalysis_archive/scaling_wrong_centre_20261223/`.
