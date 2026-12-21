# MMD sampling noise study

This study measures how much the unbiased MMD varies by chance alone, when two event sets come from the same window and so have no real difference.

Status, 11 December 2026: plan only, nothing run yet.

## Why

The paper says a kernel "responds" to a perturbation when its MMD is above zero. The perturbation curves are now the mean over windows of the signed $\mathrm{MMD}^2$. With no real difference, that mean is zero plus chance, so it comes out slightly above zero about half the time. "Above zero" is therefore not enough to say a kernel responds. We need to know how far above zero chance alone can reach.

## Not the noise floor of the paper

| | Noise floor of the paper | Sampling noise floor (this study) |
|---|---|---|
| Compares | a window with the window at the same phase in the next turn of the wheel | two subsets of events drawn from the same window |
| Contains | differences between turns: the stimulus, the recording and chance | chance only, from which events happen to be in each subset |
| Answers | Is a difference larger than the natural variation between recordings? | Is a difference larger than chance? |

In this document, "noise" always means sampling noise.

## Definitions

- **Window:** a 5 ms window of the first rotation, as in the perturbation study.
- **Subset:** a random selection of a window's events, given as a percentage of them.
- **Shared events:** events that are in both subsets.
- **Null $\mathrm{MMD}^2$:** the unbiased perturbation $\mathrm{MMD}^2$ (Eq. mmd-perturbation of the paper) between the two subsets of one window. Shared events are the same event in both subsets, so they are matched pairs and are left out of the cross similarity. When no events are shared, the equation is the standard unbiased MMD. The true value is zero, because both subsets come from the same events.
- **Null mean:** the null $\mathrm{MMD}^2$ averaged over all windows of a recording, for one seed.
- **Seed:** one random draw of the subsets in every window.

## Questions

1. **Size.** Does the sampling noise change when the subsets hold fewer events?
2. **Overlap.** Does the sampling noise change when the subsets share events?

## Hypotheses

**Hypothesis 1. The sampling noise grows as the subsets get smaller, in proportion to $1/m + 1/n$**, where $m$ and $n$ are the numbers of events in the two subsets. For two subsets of the same fraction $f$ of a window with $N$ events, $m = n = fN$, so the noise is proportional to $1/f$: halving the subsets doubles the noise. This is what theory predicts for the unbiased MMD when there is no difference.

**Hypothesis 2. For subsets of the same size, sharing events does not change the sampling noise.**

## Cases

Percentages are of the window's events.

| Case | Subset size | Shared | Only in subset 1 | Only in subset 2 | Share of each subset that is shared |
|---|---|---|---|---|---|
| 10 vs 10 | 10% | none | 10% | 10% | 0 |
| 25 vs 25 | 25% | none | 25% | 25% | 0 |
| 50 vs 50 | 50% | none | 50% | 50% | 0 |
| 50 vs 50, overlap | 50% | 25% | 25% | 25% | 1/2 |
| 75 vs 75, overlap | 75% | 50% | 25% | 25% | 2/3 |
| 90 vs 90, overlap | 90% | 80% | 10% | 10% | 8/9 |

The overlap cases share as few events as possible: 75% and 90% subsets cannot be disjoint. Two 50% subsets can share any amount, so that case uses half of each subset, the middle option.

## Measures

For every case and kernel:

- **Spread over windows:** the standard deviation of the null $\mathrm{MMD}^2$ over all windows and seeds. This is the main measure for the two questions.
- **Spread of the null mean:** the standard deviation of the null mean over the seeds. This is the quantity a cutoff would use, because the perturbation curves are also means over windows.
- **Average of the null mean:** the mean of the null mean over the seeds. It should be close to zero.

## Tests

All tests use the 3, 15 and 75 px kernels, the 392 windows of the first rotation of F1, and 20 seeds.

### Test 1. Size (Hypothesis 1)

- **Cases:** 10 vs 10, 25 vs 25 and 50 vs 50. All are disjoint, so only the size changes.
- **Compare:** the subset fraction times the spread over windows, $f \times \mathrm{SD}$. Hypothesis 1 predicts that this product is the same for all three cases.
- **Supported if** the product at 10% and at 25% is within 20% of that at 50%, for every kernel.
- **Refuted if** the product differs by more than 50% for any kernel.
- **Otherwise** the result is unclear.

### Test 2. Overlap (Hypothesis 2)

- **Cases:** 50 vs 50 and 50 vs 50 with overlap. Both use the same size, so only the sharing changes.
- **Compare:** the spread over windows.
- **Supported if** the two spreads are within 20% of each other, for every kernel.
- **Refuted if** they differ by more than 50% for any kernel.
- **Otherwise** the result is unclear.
- **Also reported:** 75 vs 75 and 90 vs 90, which show how the spread changes as more of each subset is shared.

### Comparison with subsampling

The subsampling perturbation, the full window against a subset of it, is also a comparison without a real difference. Its spread over windows, from the overnight run, is reported next to the six cases as a further reference.

### Check

- In every case and kernel, the average of the null mean must lie within three times its standard error of zero. The standard error is the spread of the null mean divided by $\sqrt{20}$. Otherwise the estimator or the subsets are wrong.
- For the disjoint cases, the null $\mathrm{MMD}^2$ of three windows must match the standard unbiased MMD from `src/` to within $10^{-9}$.

## After the tests

If both hypotheses are supported, the sampling noise at the size of a perturbation comparison can be scaled from these cases, and the cutoff for "responds" follows from the spread of the null mean. The cutoff itself is decided after the results.

## Implementation

### Scope

F1 only, then a decision on F2 to F5.

### Files

| What | Where |
|---|---|
| Compute the null $\mathrm{MMD}^2$ | `analysis/mmd_sampling_noise_study/compute.py` |
| Make the figures | `analysis/mmd_sampling_noise_study/figures.py` |
| Results and figures | `output/mmd_sampling_noise_study/<run_id>/` |
| This document | `docs/mmd-sampling-noise-study.md` |

- The scripts import the window preparation from `experiments/` and the MMD from `src/`. No existing file changes.
- The windows and settings are those of the subsampling source run `sampling_noise_20260921_210141_079777`.
- Seeds 0 to 19. Each seed draws new subsets in every window.
- `output/` is ignored by git, so the results stay on this machine.

### Outputs of a run

| File | Contents |
|---|---|
| `run_config.yaml` | Settings, source run, rotation period and where it came from, cases, seeds, git commit |
| `results.csv` | One row per window, seed, case and kernel: the event counts of the two subsets, the number of shared events, and the null $\mathrm{MMD}^2$ |
| `summary.csv` | One row per case and kernel: the three measures |
| `check.csv` | The two checks |
| `figures/` | Spread against subset size, and the spread of each case next to subsampling |

### Order of work

1. Write the scripts.
2. Trial run on 3 windows and 2 seeds, with the checks.
3. All 392 windows of F1 with 20 seeds, then report the results.
4. Decide whether to run F2 to F5.

### Expected time

About 25 minutes for F1, and about 4.5 hours for all five recordings. This scales the overnight subsampling run (137 s for F1, 455 s for F5), whose cost grows with the square of the number of events compared. It is a rough estimate.
