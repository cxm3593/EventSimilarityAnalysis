# Sim-to-real distance: results

> **Summary:** v2e is closer to real events than V2CE in all five recordings, and v2e's distance
> from real grows from F1 to F5 (MMD, 75 px kernel).

*Study 1, run on 21 and 22 December 2026. Plan: [sim-to-real-distance-study.md](sim-to-real-distance-study.md).*

## Terms

All distances below are MMD with the 75 px kernel, unless another metric is named.

- **D**, the simulator's distance: each simulated 5 ms window is compared with the real window
  from the same moment. D is the average over 40 windows per turn and all complete turns.
- **N**, the neighbouring-turn floor: the average distance between one real turn and the next.
  It was calculated in October (study 2).

We already know that simulated events differ from real ones, so D measures **how different** they
are. N is a reference for reading D, not a threshold: it shows how much real turns differ from
each other.

## 1. How different is each simulator from real?

**v2e is closer to real than V2CE in every recording.** V2CE's distance is 2.4 times v2e's in F1
and 1.5 times in F5.

| | F1 | F2 | F3 | F4 | F5 |
|---|---|---|---|---|---|
| Turns measured | 7 | 15 | 22 | 30 | 37 |
| Real to real, N | 0.038 | 0.047 | 0.014 | 0.010 | 0.004 |
| v2e to real, D | 0.076 | 0.079 | 0.093 | 0.106 | 0.131 |
| V2CE to real, D | 0.183 | 0.171 | 0.171 | 0.170 | 0.191 |

![Distance of v2e and V2CE from real for each recording, with the real-to-real distance as a reference](sim-to-real-distance-figures/distance_by_speed.png)

*Points are averages. The bars are one standard deviation: over turns for D, and over pairs of
turns for N.*

- **Both simulators are further from real than neighbouring real turns are from each other.** In
  F2, the closest case, N is 0.047 and v2e's distance is 0.079.
- **Real turns differ most from each other in F1 and F2.** N is 0.038 and 0.047 there, but only
  0.004 in F5. D should therefore not be read as "so many times N", because that ratio changes
  mostly with N.

## 2. Does v2e get worse as the wheel turns faster?

**Yes with the 75 px kernel: its distance rises from 0.076 in F1 to 0.131 in F5.** The step from
F1 to F2 is small, about the same as the variation between turns. V2CE shows no steady rise.

This depends on the metric. SWD also rises at every step, from 12.5 to 19.1. The 3 px kernel and
Chamfer do not: both are highest in F1. The 15 px kernel rises from F2 onwards.

## 3. How much did the wrong pairing change?

**A lot in F1 and F2, and little in F3 to F5.** The old comparison always used real turn 0, so
turns 1 and 2 were compared with the wrong real turn.

![Old and new v2e distances for turns 0, 1 and 2](sim-to-real-distance-figures/old_and_new_pairing.png)

Average v2e distance over turns 0, 1 and 2:

| | F1 | F2 | F3 | F4 | F5 |
|---|---|---|---|---|---|
| Old pairing | 0.091 | 0.103 | 0.093 | 0.103 | 0.128 |
| New pairing | 0.075 | 0.078 | 0.095 | 0.104 | 0.130 |

The old pairing made v2e look too far from real in F1 and F2. This hid the steady rise from F1
to F5.

## Supporting metrics

| Metric | Compared | F1 | F2 | F3 | F4 | F5 |
|---|---|---|---|---|---|---|
| **MMD, 15 px** | Real to real, N | 0.023 | 0.046 | 0.007 | 0.000 | 0.000 |
|  | v2e, D | 0.045 | 0.037 | 0.051 | 0.062 | 0.077 |
|  | V2CE, D | 0.085 | 0.084 | 0.090 | 0.092 | 0.102 |
| **MMD, 3 px** | Real to real, N | 0.007 | 0.015 | 0.000 | 0.000 | 0.000 |
|  | v2e, D | 0.027 | 0.015 | 0.013 | 0.013 | 0.014 |
|  | V2CE, D | 0.021 | 0.018 | 0.018 | 0.018 | 0.018 |
| **SWD** | Real to real, N | 5.6 | 5.9 | 2.5 | 2.0 | 1.3 |
|  | v2e, D | 12.5 | 13.2 | 15.0 | 16.3 | 19.1 |
|  | V2CE, D | 31.5 | 29.0 | 26.9 | 25.3 | 26.6 |
| **Chamfer** | Real to real, N | 8.9 | 8.5 | 6.0 | 5.5 | 5.2 |
|  | v2e, D | 11.3 | 8.2 | 8.1 | 8.3 | 8.6 |
|  | V2CE, D | 22.2 | 18.2 | 18.2 | 18.4 | 19.7 |

- **v2e is closer than V2CE in every metric and recording, with one exception.** With the 3 px
  kernel in F1, V2CE is closer (0.021 against 0.027).
- **In F2, v2e's distance is not larger than N in every metric.** It is below N with the 15 px
  kernel and Chamfer, and about equal to N with the 3 px kernel.
- **A real-to-real MMD of 0.000** means the average squared value was zero or slightly negative,
  which the unbiased estimator allows.

## Limits

- **N in F1 averages only 6 pairs of turns.** F2 to F5 have 14 to 36 pairs.
- **There is one recording per speed.** We can say v2e's distance rises from F1 to F5, but not that
  the speed itself is the cause.
- **40 windows per turn were measured, not all of them.** N used every window.
- **v2e's distance in F5 changes slowly along the recording**, between 0.121 and 0.141. The reason
  has not been investigated.
- **The scaling equivalents are provisional.** The conversion table uses these distances since 23
  December, but its scaling curve has the wrong centre ([known issue 2](known-issues.md)).

## Checks

- Turn 0 was already paired correctly, and all 2,000 of its values match the old run.
- All 44,400 values are present, and every pair of windows starts at the same time.
- **MMD averaging:** D and N are averaged as signed squared values, with the square root at the end.

**Files:** results, `summary.csv` and `run_config.yaml` are in
`output/simulator/sim_to_real_distance/all_turns_20261221_193303/`. The tables and plots are made
by `experiments/sim_to_real_report.py`.
