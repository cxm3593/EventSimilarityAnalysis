# Sim-to-real rerun and drift study

Status, 21 December 2026: plan only, nothing run yet.

## Why

The old simulator comparison paired simulated turns 1 and 2 with real turn 0
(`docs/known-issues.md`, issue 1). Its distances therefore mix the simulator's own
difference with timing differences between turns of the wheel. This study reruns the
comparison with the correct pairing, and checks how much real turns differ from each other.

## Questions

1. **Simulators.** How far are v2e and V2CE from the real events recorded at the same moment?
2. **Turns.** Does the difference between two real turns add up as they get further apart?

## Definitions

- **Turn:** one full rotation of the wheel, using the period in `rotation_period.yaml`.
  Turns are counted from 0.
- **Window:** 5 ms of events. Every comparison is between two windows.
- **Same-moment pairing:** a simulated window and the real window with the same start time.
- **Turns apart:** the number of turns between two real windows at the same wheel position.
- **Neighbouring-turn floor:** the mean distance between real windows one turn apart, over
  the whole recording. It already exists (`output/noise_floor/`) and is the reference for
  the simulators.
- **All-turns mean:** the mean distance between real windows any number of turns apart.
- **Drift:** timing differences between turns that add up, so turns further apart differ more.
- **Wander:** timing differences that go up and down without adding up.

MMD is averaged as signed $\mathrm{MMD}^2$ before the square root. SWD and Chamfer use the
plain mean.

## What we know so far

- **Old pairing, v2e, mean SWD:** in F1 it rises from 12.6 at turn 0 to 15.7 at turn 2, and
  in F2 from 12.8 to 19.3. In F3 to F5 it changes little.
- **Real turns compared with turn 0, mean SWD:** in F2, 8.1 one turn away and 14.8 two turns
  away. This looks like drift, but it covers only two steps from one starting turn.
- **An earlier note points to wander.** In August, the shifts needed to realign the turns did
  not grow with the turn number, and were about 25 ms (`docs/research-remaining.md`, item 1).
  The note does not name the recording.

## Part 1. Simulators

- **Compare:** every complete window of turns 0, 1 and 2 with same-moment pairing, for v2e
  and V2CE, in F1 to F5. This is 5,418 comparisons.
- **Metrics:** SWD, MMD with the 3, 15 and 75 px kernels, and Chamfer.
- **Reference:** the neighbouring-turn floor.

**Hypothesis 1. The old pairing raised v2e's distance in F1 and F2, but hardly in F3 to F5.**
Tested on turns 1 and 2, using the windows that are in both the old and new runs (39 of the
old 40 per turn).

- **Supported if** the mean SWD falls in F1 and F2, and changes by less than 5% in F3 to F5.
- **Refuted if** it does not fall in F1 or F2.

**Hypothesis 2. With the correct pairing, v2e's distance increases with wheel speed.**

- **Supported if** the mean SWD increases from F1 to F5 at every step, in each of the three
  turns.
- **Refuted if** F5 is not above F1.
- **Otherwise** unclear. The 75 px MMD and the equivalent rotation are reported beside it.

## Part 2. Real turns

- **Compare:** pairs of real turns, at 20 windows spread evenly over the turn.
- **Pairs:** all 21 pairs in F1, and 60 pairs drawn at random from all possible pairs in each
  of F2 to F5. Drawing from all pairs means their plain mean estimates the all-turns mean.
- **Metrics:** the same five as Part 1.

**Hypothesis 3. The difference between real turns adds up (drift).** The pairs of each
recording are sorted by turns apart and split into three equal groups: near, middle and far.

| Result, mean SWD | Meaning |
|---|---|
| Rises by more than 20% from near to middle, and again from middle to far | Drift. The difference adds up |
| Rises above the neighbouring-turn floor, then levels off | Wander. The difference does not add up |
| Stays within 20% of the neighbouring-turn floor throughout | Turns differ equally, however far apart |
| Anything else | Unclear |

**Is it the wheel, or our period?** A slightly wrong period would also add up with every
turn. To tell them apart, we measure when the blade edges pass in each turn, and compare this
with the time expected from the constant period. A steady slope means the period is slightly
wrong. An irregular curve means the wheel's speed changes.

## Figures

1. **Distance against turns apart**, one panel per recording. Each pair is a point, with the
   group means, the neighbouring-turn floor and the all-turns mean as lines. This is the main
   plot for drift.
2. **Blade-edge timing error against turn number**, in ms and degrees.
3. **Old against new v2e distance**, for turns 0, 1 and 2.
4. **v2e and V2CE distance by recording**, with the neighbouring-turn floor.

## Checks before the full run

- **Pairing:** an automated test confirms that each simulated window is paired with the real
  window from the same moment.
- **Turn 0:** its pairing was already correct, so the shared windows must give the same
  values as the old run.
- **One turn apart:** these pairs must give the same values as the neighbouring-turn run.

If a check fails, stop and report it.

## Order of work

1. Write the scripts and the pairing test.
2. Trial on a few windows of F1 and F5, with the checks and a time estimate. **Stop and
   report.**
3. After approval, run Parts 1 and 2 in full.
4. Make the figures and write the new report. It replaces
   `docs/archive/simulator-section-update-report.md`.

**Expected time:** about 3 hours for Part 2, from the speed of the October neighbouring-turn
run. Part 1 is uncertain, from about 15 minutes to several hours, because the August and
October runs ran at very different speeds. The trial will settle it.

## Files

| What | Where |
|---|---|
| Part 1 | `experiments/simulator_comparison.py` |
| Pairing test | `tests/test_simulator_comparison.py` |
| Part 2 | `experiments/turns_apart.py` |
| Results of Part 1 | `output/simulator/same_moment/<run_id>/` |
| Results of Part 2 | `output/noise_floor/turns_apart_<run_id>/` |

Each run writes `run_config.yaml` beside its results. The old scripts and results are not
changed.
