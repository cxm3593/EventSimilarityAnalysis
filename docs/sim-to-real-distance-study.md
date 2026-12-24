# Sim-to-real distance

> **Summary:** We measure how far v2e and V2CE are from real events recorded at the same
> moment, because the old comparison paired some simulated turns with the wrong real turn.

*Study 1. Done, 22 December 2026. Results: [sim-to-real-distance-report.md](sim-to-real-distance-report.md).*

## What we compare

Each simulated 5 ms window is compared with the real window from the same moment.

- **Turns:** every complete turn of the wheel, which is 7, 15, 22, 30 and 37 turns for F1 to
  F5. The old comparison used three, and paired turns 1 and 2 with real turn 0
  ([known issue 1](known-issues.md)).
- **Windows:** 40 per turn, spread evenly, so every recording is measured at the same wheel
  positions.
- **Metric:** MMD with the 75 px kernel. The 3 and 15 px kernels, SWD and Chamfer are reported
  as supporting results.

## Terms

- **Distance of a turn:** the average MMD distance over its 40 windows.
- **Neighbouring-turn floor:** how much two real turns normally differ, one turn apart. It was
  calculated in October (study 2) and is not run again. It is a reference for reading the
  simulator's distance, not a threshold.

## Questions and how we answer them

| Question | How we answer it |
|---|---|
| How different is each simulator from real? | Report its average distance, with the neighbouring-turn floor beside it as a reference |
| Does v2e get worse as the wheel turns faster? | Plot the average distance for F1 to F5, with bars for the standard deviation over turns |
| How much did the wrong pairing change? | Plot the old and new v2e distances for turns 0, 1 and 2 |

## Steps

1. Write the script, with a test that the pairing is correct.
2. Check turn 0. It was already paired correctly, so it must give the same values as the old
   run. **Done:** all five recordings match.
3. Full run, then a new report. **Done:** it took 5.3 hours.
4. **Later, if needed:** every window of every turn, about 12 hours.

**Files:** `experiments/sim_to_real_distance.py`, results in
`output/simulator/sim_to_real_distance/`.

**Calculation note:** MMD is averaged as signed squared values, and the square root is taken at
the end. The neighbouring-turn floor is calculated the same way.
