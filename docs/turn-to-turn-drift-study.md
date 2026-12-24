# Turn-to-turn drift

> **Summary:** We measure whether real turns differ more the further apart they are, to check
> that comparing neighbouring turns is a fair reference for the simulators.

*Study 12. Planned, nothing run yet (21 December 2026).*

## What we compare

Two real 5 ms windows at the same wheel position, from two different turns. No simulated
events are used.

- **Pairs of turns:** all 21 pairs in F1, and 60 random pairs in each of F2 to F5.
- **Windows:** 20 per pair, spread evenly over the turn.
- **Metric:** MMD with the 75 px kernel. The 3 and 15 px kernels, SWD and Chamfer are reported
  as supporting results.

## Terms

- **Turns apart:** 1 for neighbouring turns, 2 for turns 0 and 2, and so on.
- **Distance of a pair:** the average MMD distance over its 20 windows.
- **Neighbouring-turn floor:** the average distance of turns one turn apart. It was calculated
  in October (study 2) and is not run again. It is a reference for reading the other
  distances, not a threshold.
- **All-turns mean:** the average distance over all pairs, whatever their turns apart.

## Questions and how we answer them

The main plot shows distance against turns apart. Each pair is a point, and lines show the
neighbouring-turn floor and the all-turns mean.

| Question | How we answer it |
|---|---|
| How different are turns that are further apart? | Report their average distance, with the neighbouring-turn floor beside it as a reference |
| Do the differences add up? | Yes if the plot keeps rising with turns apart. No if it levels off |
| If they add up, is it the wheel or our rotation period? | Plot how early or late the blade edges pass in each turn. A straight line means the period is slightly wrong. An uneven curve means the wheel's speed changes |

## What we know so far

- In the old run, turns 0 and 2 differ more than neighbouring turns do on average, in all five
  recordings. This is only one pair of turns in each.

  | MMD, 75 px | F1 | F2 | F3 | F4 | F5 |
  |---|---|---|---|---|---|
  | Neighbouring-turn floor | 0.038 | 0.047 | 0.014 | 0.010 | 0.004 |
  | Turns 0 and 2 | 0.060 | 0.119 | 0.026 | 0.015 | 0.014 |

- An August check found timing shifts of about 25 ms that went up and down without growing
  ([research-remaining.md](research-remaining.md), item 1).

## Steps

1. Write the script.
2. **Short trial, then stop and report.** Pairs one turn apart must give the same values as
   study 2.
3. Run the pairs above after approval, about 3 hours.
4. **Later stage:** all 1,458 pairs, about 21 hours. The pairs already done are kept.

**Files:** `experiments/turn_to_turn_drift.py`, results in `output/turn_to_turn_drift/`.

**Calculation note:** MMD is averaged as signed squared values, and the square root is taken at
the end. The neighbouring-turn floor is calculated the same way.
