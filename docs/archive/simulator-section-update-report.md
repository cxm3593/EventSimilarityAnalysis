# Simulator section: what to update

> **Archived 21 December 2026. Do not use these numbers in the paper.** Simulated rotations 1
> and 2 were compared with real rotation 0, not with real events from the same moment (see
> `docs/known-issues.md`, issue 1). The comparison will be rerun and a new report written.
> This version is kept to compare the old and new distances.
>
> Correction to decision 2: the 40 windows are spread evenly over the whole turn. They are
> not the first 40 windows of each rotation, so the reason given there for a rerun is wrong.

This report checks the outline's Simulator Study claims against the two changes made to the perturbation study (the unbiased perturbation MMD and the mean over windows) and lists what must change before the section is drafted.

Status, 14 December 2026. The paper's Simulator Study subsections are still empty headings; the claims below are from `paper/outline.tex`.

## In short

- **The simulator distances themselves do not change estimator.** Real and simulated windows are separate event sets, so no events are matched and the unbiased perturbation MMD equals the standard unbiased MMD there (as the Methodology already says).
- **But every number in the section changes**, because it is built from two things that did change:
  1. the simulator distances and the noise floor, now **means** over windows instead of medians;
  2. the perturbation curves used for the unit conversion, now **means**, and for MMD from the **unbiased perturbation MMD**.
- **Most claims still hold in substance.** The main exceptions: the five-degree crosswalk, the noise equivalent of large-kernel MMD, and the F2 comparison with the floor, which depends on which floor is used.
- **Two decisions are needed before drafting**: which noise floor, and whether to rerun the simulator comparison on the same windows as the perturbation study (both below).

## Decisions needed

### 1. Which noise floor

Three versions exist and they give different numbers. SWD, mean over windows:

| Recording | 360-degree point of the temporal offset test | Real rotations 1-2 against rotation 0 | Whole recording, every turn against the next |
|---|---|---|---|
| F1 | 6.33 | 7.02 | 5.55 |
| F2 | 8.64 | 11.46 | 5.86 |
| F3 | 2.44 | 3.19 | 2.49 |
| F4 | 1.88 | 2.23 | 1.96 |
| F5 | 1.53 | 1.93 | 1.33 |
| Windows | one rotation (80 to 392) | 80 (40 per rotation) | 2,352 to 2,880 |

- The outline's "about 0.5 to 3 degrees for the floor" is the 360-degree point.
- The whole-recording floor uses every window of every turn, so it is the most complete. F2 is unstable along the recording (memory of the October run: its per-pair floor jumps between 1.7 and 6.6).
- **Suggestion:** the whole-recording floor, stated once in the Comparison Setup, with F2's instability mentioned.

### 2. Which windows the simulator comparison uses

- The simulator comparison runs (26 August) use the **first 40 windows of rotations 0, 1 and 2** (120 windows per simulator).
- 40 windows are 200 ms, which is about 37 degrees of a rotation in F1 but about 180 degrees in F5. So each recording covers a different part of the wheel.
- The perturbation curves, which convert the distances into equivalent magnitudes, average over **every window of a full rotation**.
- The distances vary with the phase of the wheel (blade edges against open aperture), so the converted numbers mix two different sets of windows.
- **Suggestion:** rerun the real-against-v2e and real-against-V2CE comparison on every window of the first rotation, the windows of the perturbation study. This needs a new run; its time should be measured on a trial first.

### 3. Minor: which MMD kernels to report

The outline reports SWD and the 75-pixel MMD only. The 15-pixel kernel saturates under v2e and V2CE for noise and scaling (its equivalents hit the end of the tested range), which supports keeping it out of the conversion table.

## Claim by claim

Numbers: SWD and 75-pixel MMD, F1 to F5, from `output/simulator/analysis/unit_conversion_mean/` (mean) and `output/simulator/analysis/unit_conversion/` (old, median). Simulator windows as in the 26 August runs (decision 2 is open).

### Comparison Setup

| Outline claim | Status | Old | New |
|---|---|---|---|
| Both simulators take the calibrated video, masked to the chopper region; each real window is compared with the simulated window at the same phase | Holds | | |
| Comparison between rotations of the same real recording sets the noise floor | Holds, but the floor must be defined (decision 1) | | |
| At 5 degrees, SWD and large-kernel MMD both equal about 13 px of translation or 12% scaling | **Numbers change** | 12.4 to 13.5 px, 11.7 to 12.6% | **15 to 17 px, 15% (14.6 to 15.2%)** |
| At 5 degrees, SWD equals under 1% noise, large-kernel MMD about 32% | **Large-kernel number changes** | SWD 0.74 to 0.78%; MMD 32 to 34% | SWD **0.94 to 0.97%** (still under 1%); MMD **41 to 43%** |
| Jitter of up to 16 px does not reach the distance of one degree for either metric | Holds | | At 16 px: SWD 1.23 to 1.35 against 3.2 to 5.8 for 1 degree; MMD 0.0087 against 0.023 to 0.039 |
| v2e generates 2.7 to 3.0 times real's events, V2CE 5 to 7% | Holds (event counts, no estimator involved) | | |

Why the five-degree numbers move: under temporal offset the per-window distances are skewed, so the mean at 5 degrees is about 25% above the old median (SWD 13.3 to 13.7 against 10.6 to 11.0), while translation and scaling curves barely change.

### v2e

| Outline claim | Status | Old | New |
|---|---|---|---|
| v2e run with default parameters; only resolution, 30 fps input and 1 ms timestamp resolution set | Holds | | |
| SWD: about 6 to 8 degrees, 15 to 20 px, 14 to 18% scaling | **Numbers change** | 5.8 to 7.8 deg, 15.3 to 20.1 px, 13.7 to 18.0% | **5.2 to 7.7 deg, 17 to 23 px, 15 to 20%** (F5 scaling at the end of the tested range) |
| Floor: about 0.5 to 3 degrees | Depends on decision 1 | 0.5 to 2.6 (360-degree point) | 360-degree point **0.5 to 2.8**; whole recording **0.4 to 1.6** |
| Large-kernel MMD: about 4 to 6 degrees, 10 to 15 px, 10 to 15% | **Numbers change** | 3.9 to 6.3 deg, 10.0 to 15.4 px, 9.7 to 15.3% | **3.9 to 6.2 deg, 13 to 18 px, 12 to 18%** |
| v2e distances remain well above the floor for SWD and large-kernel MMD in every recording | **Depends on decision 1** | | Holds against the whole-recording and 360-degree floors. Against rotations 1-2, F2's large-kernel MMD is barely above: v2e 0.103, floor 0.096 |
| Equivalent rotation changes little from F1 to F4 and rises slightly at F5 | Holds | | SWD 5.2, 6.3, 5.6, 6.2, **7.7** deg; MMD 3.9, 4.6, 4.2, 4.7, **6.2** deg |

### V2CE

| Outline claim | Status | Notes |
|---|---|---|
| Learned model, designed for 346 x 260, run at 462 x 260 and mapped back | Holds | |
| Snapping real events onto V2CE's pixel grid leaves SWD and MMD unchanged | Holds with means | F1 SWD 7.08 to 7.08, F5 1.27 to 1.27; MMD unchanged |
| Reducing real events to V2CE's count raises SWD by 2 to 4 without changing MMD | Holds with means | SWD +3.1 (F1) and +2.4 (F5); MMD within 0.0001. This decomposition was run on F1 and F5 only |
| Comparing both at V2CE's resolution gives the same result | Not rechecked | From `v2ce_scale_direction/`, median-based; to recheck with means if kept |
| V2CE's own equivalents | | Beyond the tested range for translation, scaling and noise in most recordings (SWD 30 to 32 in F1 and F2); about 12 to 20 deg of rotation for SWD and 8 to 10 deg for large-kernel MMD |

### Example Study

The outline and `paper/TODO.md` move it to the Discussion. Nothing to update here.

## Also outside the section

- **Methodology, Metric Evaluation Procedure**, third paragraph: describes the floor as "each real window is compared with the window at the same phase in another rotation of the same recording". It should name the floor chosen in decision 1.
- **Old figures and pages** built from medians: `output/simulator/analysis/figures/` (figure page) and `notebook/simulator_comparison.ipynb`. They would need the mean if used in the paper.

## Sources

| What | Where |
|---|---|
| New conversion (means, unbiased perturbation MMD), with old beside new | `analysis/simulator_checks/unit_conversion_mean.py`, output in `output/simulator/analysis/unit_conversion_mean/` (`old_vs_new.csv`, `crosswalk_old_vs_new.csv`) |
| Old conversion (medians, standard estimator) | `analysis/simulator_checks/unit_conversion.py`, output in `output/simulator/analysis/unit_conversion/` |
| Simulator comparison runs | `output/simulator/comparison/<trial>/20260826_*/` |
| Whole-recording noise floor | `output/noise_floor/neighbouring_turns_20261002_175852/summary.csv` |
| V2CE decomposition (recomputed here with means) | `output/simulator/analysis/v2ce_decomposition/per_window.csv` |
| Event rates | `output/simulator/event_rate_summary.csv` |
