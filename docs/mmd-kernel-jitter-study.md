# MMD kernel jitter study

Status, 1 December 2026: both tests run for F1; results below. The numbers in Observations come from results that existed before the tests.

## Research question

> **How does the RBF kernel size determine the MMD distance produced by a perturbation of events, such as random jitter over different ranges?**

Jitter is studied first.

## Definitions

### Terms

- **Kernel size:** the distance at which the similarity of two events falls to one half. The paper uses 3, 15 and 75 px. Distances are measured in (x, y, t/42), with t in microseconds.
- **Similarity:** the kernel value of two events. It is 1 if they are identical and falls towards 0 as they move apart.
- **Reference window and perturbed window:** a perturbation turns a reference window into a perturbed window.
- **Jitter range:** the maximum random displacement of an event along each of the x and y axes, in either direction. Each event is displaced independently.

### The MMD equation

In full names:

$$
\mathrm{MMD}^2 = \text{reference similarity} + \text{perturbed similarity} - 2 \times \text{cross similarity}
$$

- **Reference similarity:** the mean similarity between two different events of the reference window.
- **Perturbed similarity:** the mean similarity between two different events of the perturbed window.
- **Cross similarity:** the mean similarity between an event of the reference window and an event of the perturbed window. Each event paired with its own perturbed copy is left out.

In symbols:

| Symbol | Full name |
|---|---|
| $A$ | Reference similarity |
| $B$ | Perturbed similarity |
| $C$ | Cross similarity |

$$
\mathrm{MMD}^2 = A + B - 2C
$$

This is the unbiased perturbation MMD of the paper. The MMD distance is $\sqrt{\max(\mathrm{MMD}^2, 0)}$.

### The equation as two decreases

In full names:

$$
\mathrm{MMD}^2 = (\text{reference similarity} - \text{cross similarity}) - (\text{cross similarity} - \text{perturbed similarity})
$$

- **First decrease:** reference similarity − cross similarity. For jitter, this is the effect of moving one event of each pair.
- **Second decrease:** cross similarity − perturbed similarity. For jitter, this is the further effect of moving the other event, independently.

In symbols:

$$
\mathrm{MMD}^2 = (A - C) - (C - B)
$$

Two facts follow from the definitions and need no test:

- Jitter does not change $A$ (reference similarity), because $A$ uses only the reference window.
- $A$ (reference similarity) grows with the kernel size, because a larger kernel gives every pair a higher similarity.

## Observations

### MMD distance

F1 medians over the 392 windows of the first rotation:

| Jitter range | 3 px kernel | 15 px kernel | 75 px kernel |
|---|---|---|---|
| 2 px | 0.0006 | 0.0007 | 0.0001 |
| 6 px | 0.0044 | 0.0059 | 0.0012 |
| 16 px | 0.0111 | 0.0312 | 0.0084 |

- The 15 px kernel gives the largest distance of the three at every tested jitter range from 1 to 16 px, in all five recordings.
- The 3 px and 75 px kernels give similar distances only near 16 px. At 2 px, the first is about five times the second.

### The two decreases

F1 window 196, jitter range 16 px, values in units of $10^{-6}$:

| Kernel | $A$ (reference) | $C$ (cross) | $B$ (perturbed) | First decrease $A - C$ | Second decrease $C - B$ | $\mathrm{MMD}^2$ |
|---|---|---|---|---|---|---|
| 3 px | 264 | 125 | 96 | 139 | 29 | 110 |
| 15 px | 11,790 | 9,573 | 8,264 | 2,217 | 1,308 | 909 |
| 75 px | 158,039 | 156,095 | 154,221 | 1,944 | 1,875 | 69 |

Windows 98 and 293 show the same pattern.

## Hypotheses

**Definition.** For a given perturbation at a given level, the **matching kernel size** is the kernel size that gives the largest MMD distance. For jitter, the level is the jitter range.

**Hypothesis 1. At a given jitter range, there is one matching kernel size.** As the kernel grows, the MMD distance increases up to the matching kernel size and then decreases.

**Hypothesis 2. The matching kernel size depends on the jitter range.** A larger jitter range has a larger matching kernel size.

## Tests

Both tests use the unbiased perturbation MMD distance, as the median over the 392 windows of the first rotation of F1, and the same kernel sizes: 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 75, 100, 150, 200 and 300 px.

### Test 1. One jitter range, many kernel sizes (Hypothesis 1)

- **Fixed:** jitter range, 16 px.
- **Varied:** kernel size.
- **Plot:** MMD distance against kernel size.
- **Expected:** one peak between 3 px and 75 px, because the 15 px kernel already gives a larger distance than both.
- **Supported if** the distance rises to one peak and then falls.
- **Refuted if** there is more than one peak, or no peak.

### Test 2. A few jitter ranges, many kernel sizes (Hypothesis 2)

Only if Test 1 supports Hypothesis 1.

- **Varied:** jitter range, 2, 8, 32, 64 and 128 px. This covers a wide range with few levels. 32, 64 and 128 px are beyond the range used in the paper.
- **Repeated at each jitter range:** Test 1.
- **Plot:** MMD distance against kernel size, one curve per jitter range, and the matching kernel size against jitter range.
- **Supported if** the matching kernel size never decreases from one jitter range to the next, and the one at 128 px is at least two kernel sizes further along the list than the one at 2 px.
- **Refuted if** it stays within one kernel size on the list, or decreases by two or more.
- **Otherwise** the result is unclear.

### Check

At jitter ranges that the overnight run also used (2, 8 and 16 px), $\mathrm{MMD}^2$ of the 3, 15 and 75 px kernels must match the recorded value in every window, to within $10^{-9}$.

If the matching kernel size is the first or last of the 15 sizes, the true peak may lie outside them. That jitter range then counts as unclear.

## Implementation

### Scope

F1 only for now.

### Files

| What | Where |
|---|---|
| Compute the distances | `analysis/mmd_kernel_jitter_study/compute.py` |
| Make the figures | `analysis/mmd_kernel_jitter_study/figures.py` |
| Results and figures | `output/mmd_kernel_jitter_study/<run_id>/` |
| This document | `docs/mmd-kernel-jitter-study.md` |

- The scripts import the jitter, the matched pairs and the window preparation from `experiments/` and the MMD from `src/`. No existing file changes.
- The run uses the F1 windows, jitter seed and settings of the source run `spatial_20260922_181016_100519`, so the windows and the random jitter directions are the same as in the overnight run.
- `output/` is ignored by git, so the results stay on this machine.

### Outputs of a run

| File | Contents |
|---|---|
| `run_config.yaml` | Settings, source run, rotation period and where it came from, kernel sizes, jitter ranges, git commit |
| `results.csv` | One row per window, jitter range and kernel size: $A$, $B$, $C$, $\mathrm{MMD}^2$ and the MMD distance |
| `summary.csv` | One row per jitter range and kernel size: median and 5th to 95th percentiles of the distance over the windows |
| `matching_kernel_size.csv` | One row per jitter range: the matching kernel size and its median distance |
| `check.csv` | The check against the recorded values |
| `figures/` | One plotly HTML per test |

### Order of work

1. Write the scripts.
2. Trial run on 3 windows, with the check against the recorded values.
3. Test 1 on all 392 windows, then report the result.
4. Test 2, only if Test 1 supports Hypothesis 1.

### Expected time

At most about 3 minutes for Test 1 and 15 minutes for Test 2. This scales the overnight run (435 s for 4,704 F1 comparisons with 3 kernels) to 15 kernels.

## Results (F1)

Run: `output/mmd_kernel_jitter_study/20261201_182518/`. The check passed at every jitter range and kernel size it covers: the overnight run's $\mathrm{MMD}^2$ was reproduced in all 392 windows, with a largest difference of $1 \times 10^{-16}$.

### Test 1: Hypothesis 1 is supported at 16 px

| Kernel (px) | 1 | 3 | 5 | 7 | 10 | 15 | 20 | 30 | 50 | 75 | 150 | 300 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MMD distance | 0.0021 | 0.0111 | 0.0196 | 0.0259 | 0.0308 | **0.0312** | 0.0283 | 0.0217 | 0.0135 | 0.0084 | 0.0025 | 0.0011 |

- The distance rises to one peak and then falls, in the median and in each of the 392 windows.
- The matching kernel size is 15 px. The 10 px kernel is only 1.4% lower, so the peak lies around 10 to 15 px.

### Test 2: Hypothesis 2 is supported

| Jitter range (px) | 2 | 8 | 16 (Test 1) | 32 | 64 | 128 |
|---|---|---|---|---|---|---|
| Matching kernel size (px) | 7 | 10 | 15 | 20 | 30 | 50 |
| MMD distance there | 0.0009 | 0.0116 | 0.0312 | 0.0705 | 0.1346 | 0.2357 |

- The matching kernel size never decreases, and it is five sizes further along the list at 128 px than at 2 px.
- No matching kernel size is the first or last of the 15 sizes.
- It grows more slowly than the jitter range: 64 times the jitter range gives about 7 times the matching kernel size.

### Limits

- One recording (F1) and one random draw of jitter per window.
- The matching kernel size is one of 15 listed sizes, so it is only known to within its neighbours on the list. At 8 px, the 7 px and 10 px kernels differ by 1.0%, and at 64 px, the 30 px and 50 px kernels differ by 0.2%.
- At 2 px, the distances are small and the matching kernel size of single windows varies, most often 5, 7 or 10 px. At the smallest and largest kernels, the median distance is zero.
- The tests show that a matching kernel size exists and grows with the jitter range. They do not show why.

## Sources of the numbers

- MMD distances: `output/perturbation/unbiased_perturbation_mmd_20261116_191351/unbiased/spatial_jitter_summary.csv`.
- $A$, $B$ and $C$: `docs/unbiased-mmd-meeting/data_example_f1.csv`, windows 98, 196 and 293.
