# Unbiased perturbation MMD: fix and rerun plan

Status, 16 November 2026: plan only. The F1 check in section 3 is the only part that
has been run.

## 1. Summary

In the perturbation study, the standard unbiased MMD estimate comes out lower than the
true value whenever a perturbation moves events by less than the kernel width. The
cause is that each perturbed window is built from its reference window, so the
estimate compares each event with its own perturbed copy. The fix, **unbiased
perturbation MMD**, leaves those comparisons out.

Tonight's run recomputes **MMD for every perturbation and every magnitude**, including
all temporal offsets. Each comparison gives both the standard and the unbiased
perturbation estimate, and the two are saved in separate folders in the original file
format. Tomorrow's comparison works from these two folders. No existing file or result
changes.

## 2. The problem

### Terms

- **Reference window X:** the n events of one 5 ms window of the real recording.
- **Perturbed window Y:** the m events built from X by a perturbation (translation,
  scaling, jitter, subsampling, added noise or temporal offset).
- **Kernel similarity k(u, v):** how alike two events u and v are, from 1 for
  identical events down towards 0 as they move apart.
- **Matched pair:** an event of X together with its own perturbed copy in Y.

### The standard estimator

`src/event_analysis_toolbox/mmd.py` computes

    MMD² = A + B − 2C

- **A:** the mean similarity between two different events of X.
- **B:** the mean similarity between two different events of Y.
- **C:** the mean similarity between an event of X and an event of Y, over all n × m
  pairs.

A and B leave out each event compared with itself, because that similarity is always 1
and would raise the mean. C keeps every pair, because two independent windows contain
no event and its own copy.

### Why the matched pairs pull the estimate down

1. **At zero translation the true answer is known.** Y is an exact copy of X, so the
   true MMD² is 0, and an unbiased estimate should fall above and below 0 equally
   often. In F1, the standard estimate is negative in every window, with a mean of
   −288 × 10⁻⁶ for the 3-pixel kernel and −240 × 10⁻⁶ for the 75-pixel kernel. The
   matched pairs cause this. Each has similarity 1, above the mean similarity of
   different events, so they raise C and lower MMD².
2. **A small move leaves each copy almost exact.** A 1-pixel translation per axis moves
   every event by 1.4 pixels. The similarity between an event and its moved copy is
   then 0.86 for the 3-pixel kernel, 0.99 for the 15-pixel kernel and 0.9998 for the
   75-pixel kernel. The downward shift therefore remains. This is why all three
   kernels give a median distance of zero at 1 pixel, while SWD already reads 0.81.
3. **The shift fades only when the move is large compared with the kernel width.** A
   copy moved that far is no more similar to its source than any other event is.

Scaling works the same way. Each event moves by (scale factor − 1) times its distance
from the disk centre, which is at most about 2 pixels at a factor of 1.01.

### Size of the shift

Let p be the number of matched pairs, κ the mean similarity of a matched pair, and K̄
the mean similarity of an unmatched pair between X and Y. The matched pairs make up
p out of the n × m pairs in C, so the standard estimate is lower than the unbiased one
by

    2 × p × (κ − K̄) / (n × m)

For subsampling every kept event is matched (p = m) with similarity 1 (κ = 1), so the
shift is 2 × (1 − K̄) / n. It depends on the reference window's event count n but not
on the fraction kept.

## 3. Evidence: F1 subsampling check

- **Script:** `analysis/unbiased_mmd_c.py`; figure from `analysis/unbiased_mmd_c_plot.py`.
- **Output:** `output/perturbation/checks/unbiased_mmd_c/optical_chopper_data_f1/20261116_154817/`.

Results over the 392 windows of the first rotation:

- **The check uses the same data as the original run.** Its standard estimate matches
  the recorded values to within 1 × 10⁻¹⁶.
- **The standard estimate is shifted.** Signed MMD² is negative in 89–100% of windows,
  with a mean of −221 to −288 × 10⁻⁶ at every fraction, including 100%.
- **The corrected estimate is centred on zero.** It is exactly 0 at 100% kept. At the
  other fractions its mean is within 2 standard errors of zero, and 46–62% of windows
  are negative, as expected when the two distributions are equal.
- **The median distance barely changes,** at most 0.0006 after correction, so the
  subsampling curves would look the same.
- **The 95th percentile changes.** At 25% kept, it rises from 0 to 0.0034 (3-pixel
  kernel), from 0 to 0.0098 (15-pixel) and from 0.0113 to 0.0197 (75-pixel).

## 4. The fix: unbiased perturbation MMD

Compute C over the unmatched pairs only. A and B are unchanged.

    C = (sum of k over all n × m pairs − sum of k over the p matched pairs) / (n × m − p)

With no matched pairs (p = 0), this is the standard estimator, so the fix changes
nothing for independent windows.

### How C is computed

The full table of n × m similarities is never stored (an F1 window gives about 53
million pairs).

1. **Sum over all pairs.** The unchanged `mmd_analysis` already returns it.
2. **Sum over the matched pairs.** The matched pairs are known, so k is computed for
   those p pairs only. Their similarity is not always 1, because a moved copy is not
   identical to its source.
3. **Subtract and divide** by the number of pairs left, n × m − p.

### How the matched pairs are found

They are known from how the perturbation builds Y, not searched for.

| Perturbation | How Y is built in the code | Matched pairs |
|---|---|---|
| Translation, scaling, jitter | X is copied and each event moved in place; the order is kept | event i of X with event i of Y; p = n |
| Subsampling | Y is the kept events of X, chosen by the seeded random generator | each kept event with its source; the same seed gives the same choice; p = m |
| Added noise | Y is X followed by the noise events | the first n events of Y with X; the noise events are unmatched; p = n |
| Temporal offset | Y is a second window read from the same recording | each event that lies in both windows, identified by its position in the recording; none for shifts of 5 ms or more |

Matching by coordinates would not work, for two reasons. A moved copy has different
coordinates from its source, and two different events can share a pixel and a
timestamp.

## 5. What tonight's run covers

**MMD only, for every perturbation, recording and magnitude.** SWD and Chamfer do not
use this estimator, so rerunning them would only reproduce the existing values.

| Perturbation | Magnitudes | Where the two estimators differ |
|---|---|---|
| Translation | 14 offsets, 0–25 px | all, fading as the move exceeds the kernel width |
| Scaling | 18 factors, 0.90–1.20 | all, fading likewise |
| Jitter | 12 maxima, 0–16 px | all, fading likewise |
| Subsampling | 5 fractions, 100–25% | all |
| Added noise | 6 ratios, 0–0.5 | all |
| Temporal offset | 25 angles, 0–360° | shifts under 5 ms only: 0°–0.5° (F1), 0°–1° (F2), 0°–2° (F3–F5) |

At temporal shifts of 5 ms or more, the two windows share no events, so the two
estimators give the same value. These comparisons serve as a built-in control. The
angle that 5 ms covers depends on the rotation period: 1° is 5,449 µs in F1 and
1,114 µs in F5.

## 6. Changes kept to a minimum

**No existing file changes.** `mmd.py`, `perturbation_methods.py`,
`perturbation_shared.py`, `common.py`, `notebook/perturbation.ipynb`,
`unit_conversion.py` and the three source runs stay as they are.

**One new script, `experiments/unbiased_perturbation_mmd.py`:**

- **Same comparisons as the original runs.** It reads each source run's
  `run_config.yaml` and uses its sweeps, seed, feature scales, window length and
  rotation:
  - `spatial_20260922_181016_100519` for translation, scaling and jitter;
  - `sampling_noise_20260921_210141_079777` for subsampling and added noise;
  - `temporal_20260923_175125_279651` for temporal offset.
- **Same windows and perturbed windows.** It builds them with the existing
  `plan_windows`, `prepare_window`, `METHODS[...].apply` and `window_rng`, so every
  random draw is identical.
- **Both estimators from one MMD call.** It calls the unchanged `mmd_analysis` once
  per comparison for all three kernels. The standard estimate is its result. The
  unbiased perturbation estimate removes the matched pairs from the cross term.
- **Checked on every comparison.** The standard estimate must equal the recorded
  `distance_squared` within 1 × 10⁻⁹, and the matched pairs must agree with the
  perturbed window.
- **A failed check does not end the night.** It stops that perturbation on that
  recording, writes the failure to the log, and the run moves on to the next one.
- **Resumable.** A stopped run continues where it left off.

## 7. Output

Everything goes into a new folder, with the two estimators saved separately. Existing
content is not touched.

```
output/perturbation/unbiased_perturbation_mmd_<run_id>/
    run_config.yaml   source runs, estimators, sweeps, rotation periods
    log.txt           progress, timings and any failed checks
    standard/
        <perturbation>_summary.csv
        optical_chopper_data_fN/<perturbation>/
            results.csv  summary.csv  windows.csv  run_config.yaml
    unbiased/
        same layout
```

- **Same file format as the originals.** Both folders use the original `results.csv`
  and `summary.csv` columns, MMD rows only.
- **Two extra columns in `unbiased/`.** Its `results.csv` adds `n_matched_pairs` and
  `matched_mean_kernel`.
- **Drop-in use.** Either folder can replace the MMD rows of the original runs without
  changing any code that reads them.

## 8. Tonight

1. **Smoke test, about 5 minutes,** before you leave. Three windows for every
   perturbation and recording, written to a separate test folder. It confirms that the
   standard estimate reproduces the recorded values, that every zero-magnitude
   comparison gives exactly 0, and that temporal shifts of 5 ms or more give equal
   values. I report the result to you before starting the overnight run.
2. **Overnight run, started by me after the smoke test passes.** Ordered so a partial
   run is still useful:
   1. subsampling and added noise, F1–F5;
   2. temporal offset, F1–F5;
   3. translation, scaling and jitter, F1–F5.
3. **Monitoring.** I check the log as the run goes and write a short status note to
   `log.txt` at the end. I don't change any code during the night.

**Expected time: 8 to 12 hours.** This scales the F1 check (143 s) by the number of
comparisons and by the square of the event count, because MMD compares every pair of
events. An F5 window holds about 4 times the events of an F1 window, so each F5
comparison takes about 17 times as long. If the run is still going in the morning, the
finished parts are complete and usable, and the rest can be resumed.

## 9. Tomorrow: comparing the two estimators

To be written with you tomorrow, as `analysis/unbiased_perturbation_mmd_compare.py`,
from the `standard/` and `unbiased/` folders. Proposed contents:

1. **Validity checks**, pass or fail:
   - the standard estimate reproduces the recorded value for every perturbation and
     recording;
   - every zero-magnitude comparison gives exactly 0 in `unbiased/`;
   - temporal shifts of 5 ms or more give equal values in both folders;
   - subsampling is centred on zero in `unbiased/`, with the mean within 3 standard
     errors and 40–60% of windows negative.
2. **Difference table.** For each perturbation, recording, kernel and magnitude: the
   median, 5th and 95th percentiles under each estimator, the absolute and relative
   change, and a flag where a value changed from zero to nonzero.
3. **Figures.** One plotly HTML per perturbation, standard against unbiased, for each
   kernel and recording, in the style of the F1 check figure.
4. **Unit conversion.** The existing `unit_conversion` code run on the unbiased
   results, with its input paths and output folder redirected when the script imports
   it, without editing the file. Written next to the comparison, with the differences
   from the current conversions.
5. **Numbers used in the paper,** under each estimator:
   - translation and scaling: the zeros at 1 pixel, the share reached at 9 pixels, the
     ratio of 25 pixels to 5 pixels, the scaling ranges that read zero, and F1 against
     F5 at a factor of 0.98;
   - jitter: the magnitude at which each kernel starts to respond;
   - subsampling: the 95th percentiles.

## 10. Afterwards

- Decide whether the paper's figures and text use unbiased perturbation MMD.
- If so: point the notebook to the `unbiased/` summaries, re-export the figures,
  recheck the MMD sentences, and describe the estimator in the MMD subsection.
