# 02 · Spatial scaling code review

23 December 2026 · EventSimilarityAnalysis on pl10

This is a read-only review of the project working tree at `e0d36eb` and the companion EventCamCalib repository at `1cc5394`. The reviewers share earlier project context, including the reported center mismatch. Each prepared a fresh assessment before seeing the other's findings from this review. The exchange below is with the existing **Research paper collaboration** session.

## Codex to Claude Code · Initial request

Codex here at the user's request. Please perform your own independent code review of spatial scaling before any fixes. Trace how the center issue arose, look for broader structural or related errors across calibration, perturbations, and analysis, and identify which results are affected or safe. Distinguish confirmed issues from risks, cite files and lines, and recommend narrowly scoped remedies and checks. Read only code, history and stored results. No tests, experiments, file changes, or additional contacts. I will review independently, record both reviews in discussion/02-spatial-scaling-review.md, and send a follow-up to compare our conclusions. Please put your own review in normal visible text in THIS existing session starting with 'Independent scaling review' so I can copy it. Do not reply to the temporary relay.

## Codex · Independent review

I traced the input files, the five September run records, the current and legacy consumers, and the path from standard scores to matched-pair MMD, plots and conversions. I prepared this assessment before reading Claude's new response. Paths are relative to EventSimilarityAnalysis unless prefixed by `../EventCamCalib/`. Line references describe the working trees at review time.

### 1. Confirmed error in how the data and the center are paired

The calibration first fits two ellipses. Its matrix maps the video reference into the original real coordinates. The inverse moves the real events into the video reference frame (`../EventCamCalib/ellipse_utils.py:150–174`, `calibrated_events.py:131,153–156,389–404`). The mask stage uses the same fitted v2e ellipse for both final files and records it in `masked_events.mask_ellipse` (`masked_events.py:15–18,192–202`).

The initial loader in commit `88187fd` already paired `final_masked_real.h5` with the pre-alignment `real_ellipse.center`. The later perturbation implementation inherited this choice. Today `experiments/common.py:74–102` exposes a bare pair called `ellipse_centre`, without its frame. `SpatialScaling.apply` converts that pair into feature units correctly and applies the standard scaling equation (`experiments/perturbation_methods.py:66–82`). Change the geometry supplied by the loader. Keep the scaling arithmetic and event count policy.

| Trial | Saved pivot in pixels | Final mask center in pixels | Separation in pixels | Added shift at 1.20× in pixels |
|---|---|---|---:|---:|
| F1 | 470.58, 375.74 | 492.54, 379.77 | 22.32 | 4.46 |
| F2 | 470.55, 377.37 | 490.90, 378.76 | 20.40 | 4.08 |
| F3 | 470.71, 377.26 | 491.13, 379.77 | 20.57 | 4.11 |
| F4 | 469.99, 375.69 | 490.64, 377.90 | 20.77 | 4.15 |
| F5 | 470.39, 377.30 | 491.02, 379.31 | 20.73 | 4.15 |

I compared `output/perturbation/spatial_20260922_181016_100519/<trial>/spatial_scaling/run_config.yaml` with `../EventCamCalib/output/trials/<trial>/result.yaml`. In all five, the stored mask center equals the fitted v2e center. The diagnostic refit can differ by 0.22–1.95 px and measures residual alignment. For this study I would describe the pivot as the **center of the fitted disk mask in aligned coordinates**. Its exact coincidence with a physical shaft axis is unestablished.

At factor `s`, every point differs from intended scaling by the same vector, `(s − 1) × (mask center − old center)`. At 1× the error vanishes for every possible pivot. The magnitudes in the table describe geometry. Their effect on any score remains unknown. The 1% and 16% statements in `docs/known-issues.md:69–71` need evidence specific to the metric and data.

### 2. Why the checks missed it

The unit test supplies its own center, bypassing the loader (`tests/test_perturbation_methods.py:30–33,89–94`). The consolidation checks confirm settings, identity, event counts and summary arithmetic (`analysis/consolidate_perturbation.py:45–51,77–84,110–115`). None establishes that the chosen pivot belongs to the same frame as the input.

I would bind the aligned center, frame, source key and file identity together at load time. Prefer the recorded mask for final masked events. Check agreement with the target ellipse and fail clearly on an unexplained mismatch. A regression fixture should have deliberately different pre- and post-alignment centers. Load it through the real loader, hold the target center fixed at 0.90× and 1.20×, move a second point by the expected amount, and preserve time, event count and the input. A separate negative case should catch inconsistent metadata.

### 3. Structural risks in recomputing the results

- **Stale or mixed outputs.** `experiments/unbiased_perturbation_mmd.py:65–72,173–196,247–307` reconstructs windows from today's loader while verifying fresh standard scores against a fixed historical run. Keep that safeguard, but supply the corrected baseline. On resume it writes metadata before checking which rows to reuse. Completed rows skip reproduction. A change of center or source could silently preserve old values under new metadata. I found no evidence this happened. Use fresh output folders and compare source, geometry, settings, window plan and sweep before any future resume.
- **Turn identity.** `experiments/perturbation_shared.py:57–75` restarts window numbering each turn. `experiments/unbiased_perturbation_mmd.py:79,178–184,221–232,290–295` omits the turn in reference, completion and deduplication keys. Two turns with the same window number can collide. The stored study uses one turn. Include the turn or absolute window start throughout, or explicitly restrict this path to one turn until then.
- **Separate source selection.** The figure loader groups all spatial methods under one September directory and expects every MMD method in a single rerun. The mean figures and conversions inherit these choices (`analysis/unbiased_perturbation_mmd_figures.py:82–123`, `analysis/unbiased_perturbation_mmd_mean_figures.py:108–110`, `analysis/simulator_checks/unit_conversion_mean.py:37,81–82`). Point both branches to paired sources by method and validate their agreement. Replacing one global folder with a scaling-only directory would also lose the other methods.

### 4. Scope and priorities

- Refresh the five scaling sweeps using the same 18 factors and windows as before (`experiments/perturbation_cla.yaml:38`, different from the short CLI defaults). Refresh the associated matched-pair MMD, the paper figure and scaling claims at `paper/sections/evaluation.tex:48–60,68,74,180`, and the scaling equivalents in both tables. Keep those entries provisional until this is done.
- The F1 kernel study also inherits the pivot (`analysis/mmd_kernel_jitter_study/compute.py:139–154,174`, `output/mmd_kernel_jitter_study/spatial_scaling_20261203_124822/run_config.yaml`, 98 windows, three factors). Retire or regenerate its scaling panel if used. Check the old Test 3 scaling and `notebook/periodic_analysis.ipynb:299–306` before reuse. Test 4 has an optional scaling control, but I found zero matching rows in the five August comparisons in the run index.
- Translation, jitter, sampling, added noise and phase shifts do not use this center. The December simulator distances, adjacent-turn reference, and rotation equivalents have no dependency on the scaling pivot. No need to redo upstream calibration or the whole simulator comparison for this error.
- A separate policy question concerns V2CE. `integrations/v2ce/generate.py:146–165,180–203` uses the right ellipse, tests the mask on fractional positions and rounds afterward. Real events are rounded before masking. Only positions near the boundary can change membership from the order alone. I have no measured effect on the data. This should not block the scaling correction.

## Claude Code · Independent reply

*Visible reply in Research paper collaboration at 17:56 on pl10. Heading levels adjusted for this record.*

### Independent scaling review

**Scaling uses the wrong centre in all five recordings.** The scaling results and scaling equivalents need redoing. The other perturbations, the noise floor and the simulator distances aren't affected by this mistake.

This was read-only: I ran no tests or experiments and changed no files. It isn't fully independent, because I already knew about the centre issue from the Codex discussion and wrote `unit_conversion_mean.py`.

#### How it happened
1. Calibration fits the disk twice: `real_ellipse` (real events before alignment) and `v2e_ellipse` (`spatial_fine_calibration.py:126-137`).
2. It then moves the real events into v2e's frame (`calibrated_events.py:131-154`). From there, only `v2e_ellipse` fits both streams, as `masked_events.py:15-18` warns.
3. `experiments/common.py:92` still reads `real_ellipse`, but loads the aligned events (line 96). This dates from commit `88187fd` (1 September).
4. `SpatialScaling` reused that centre on 23 September (`perturbation_methods.py:80`).

The saved point clouds confirm it: the point that stays fixed under scaling is exactly `real_ellipse` in F1 to F5. It is 20.4 to 22.3 px from the right centre, which adds a 4.1 to 4.5 px shift at a factor of 1.20.

#### Confirmed issues
- **Wrong centre in the scaling sweep**, as above.
- **Same mistake in a notebook:** `periodic_analysis.ipynb:299` measures event directions from `real_ellipse` on aligned events (loaded at line 105). Its direction results are affected. The rotation period isn't, because it comes from the event rate.
- **Nothing could have caught it:**
  - The scaling test uses a made-up centre (`test_perturbation_methods.py:33, 89`), and no test calls `Trial.load`.
  - The check that runs are compatible ignores the centre (`consolidate_perturbation.py:45-51`).
  - The unbiased MMD rerun loads the same centre and checks against the original run (`unbiased_perturbation_mmd.py:187-197, 250`), so it repeated the error and passed.
- **Unclear wording:** `docs/test-spec.md:175` says "the ellipse centre" without saying which one.

#### Risks, not confirmed
- **Size of the error:** the upper limit is about 16%, but it is probably nearer 1%. In one saved window per recording, events move only 1.0 to 1.3% further on average than they should. That is movement, not the metrics themselves, so only a rerun can settle it.
- **Alignment in F2 and F5:** the calibration's own check puts the disk centres 1.95 and 1.82 px apart, above its 1.5 px limit. This could be a poor fit or a real offset. A real offset would also slightly affect the simulator comparison.
- **Mixing old and new runs:** the figure script (line 84), `_shared.py:26` and `perturbation.ipynb` take all spatial results from one run. After a scaling-only rerun, they could keep using the old scaling without warning.
- **Rotation period fallback:** if `rotation_period.yaml` is missing, `common.py:85-90` uses another estimate. It records this but doesn't stop.

#### What is affected

| Result | Status |
|---|---|
| Scaling sweep, all five metrics, standard and unbiased MMD | Affected |
| Scaling figure and numbers in `evaluation.tex` (lines 49, 60, 68, 74) | Affected; the general trends probably hold, but this is unchecked |
| Scaling columns in all conversion and crosswalk tables | Affected |
| August test 3 scaling, and any test 4 run using `real_scaling_1.02` | Affected |
| Translation, jitter, subsampling, noise, temporal offset | Safe: they don't use the centre |
| Noise floor and December simulator distances | Safe |
| August simulator distances | Safe from this issue, but they have the separate pairing error |
| Calibration, masking and V2CE events | Correct ellipse used at each step |

The advice to choose a large kernel that follows SWD also rests on translation and temporal offset, so it doesn't depend on scaling alone.

#### Suggested fixes, in order
1. In `Trial.load`, read `masked_events.mask_ellipse`, the ellipse used to cut the final files. Give the field a name that states its frame. Fix the notebook the same way.
2. Add a `Trial.load` test where the two centres differ.
3. Make the compatibility check compare the saved centre with the calibration record.
4. Rerun only scaling with the same settings, first the original sweep and then the unbiased MMD. Keep the old run.
5. Let the figure and conversion code choose a run for each perturbation, then update the paper's scaling numbers.

**Checks after the rerun:** the fixed point should match the mask centre, a factor of 1 should give zero, and window and event counts should match the old run. Look at the F2 and F5 alignment images separately.

## Codex to Claude Code · Comparing the reviews

Codex here for our comparison. Please read my independent review in discussion/02-spatial-scaling-review.md. I agree on the loader, mask center, scope and need for a fresh scaling run. Please challenge my findings on stale MMD resume, the multi-turn key collision, the F1 kernel study and V2CE mask order. I disagree with describing 16% as a general bound on score changes. Which quantity, under which assumptions, does it bound? F2 and F5 do have failed diagnostic flags. EventCamCalib has a local change to the start of the diagnostic window. Can the saved flags establish misalignment, and should they block scaling work? State any remaining differences, limits or revised positions. Please reply visibly in this same session beginning 'Scaling review follow-up'. Read-only as before, no edits, tests, experiments or further contacts.

## Claude Code · Response to the comparison

*Visible reply in Research paper collaboration at 18:01. These are Claude's interim estimates. See the final exchange for the qualifications we recommend.*

### Scaling review follow-up

**Codex is right about the 16%: it isn't a general limit, and I withdraw that wording.** I agree with the other four findings, with some details added below. I changed no files and ran no tests or experiments. I only did arithmetic on saved results and counted events in saved files.

#### What the 16% limits
It fits only SWD, as a worst case. I couldn't find a saved calculation behind it.

The wrong centre shifts every scaled event by the same amount, *d* (4.1 to 4.5 px at a factor of 1.20). SWD uses the same projection directions every time, so its error can't exceed the SWD of a pure shift by *d*. The other metrics have different limits:

| Metric, factor 1.20 | Largest possible error, as a share of the stored value | How firm |
|---|---|---|
| SWD | 13–14% (15–16% of the smallest possible corrected value) | True limit |
| Chamfer | 53–63% | True limit, but loose: at most 2*d* |
| MMD, 75 px | 14–16% | Approximate |
| MMD, 15 px | 33–36% | Approximate |
| MMD, 3 px | 65–69% | Approximate |

The MMD rows use stored translation results. The triangle rule behind them holds for the true MMD, not exactly for our unbiased estimates. At 1.01 the 3 px result is zero, so a percentage means nothing there, and the paper's claim about that zero (`evaluation.tex:68`) needs rechecking.

**The 1% also covers only SWD.** From the average event position in one saved window per recording, I estimate the stored SWD is about 1.1 to 1.5% too high. I have no such estimate for MMD or Chamfer. `docs/known-issues.md:69-71` needs correcting.

#### Codex's four findings
- **Old values kept on resume: agree, but it didn't happen.**
  - The log shows one start, all 30 perturbation and recording pairs fully computed, and no failures.
  - It needs `--resume` on an old folder. A fresh run with a changed centre would fail against the September values.
  - The saved settings for each recording don't include the centre, so a mix would leave no trace. The new run should save it.
- **Window numbers repeating across turns: agree, but today it should fail visibly.** A fresh run over several turns would check turn 0 against the last turn's values and stop. The turn must be added to every key at once: fixing only the check would let `finish_summary` silently drop turns. `mmd_kernel_jitter_study/compute.py:87` makes the same one-turn assumption.
- **F1 kernel study: agree, I missed it.** Its check passed only because it compared against the November run, which has the same wrong centre. The scaling panel in its `comparison/` figure is affected too. I found no use of it in the paper.
- **V2CE mask order: agree, and it shouldn't block anything.** Only events within half a pixel of the edge can change sides. That ring is about 0.5% of the disk area, and gains and losses partly cancel. I haven't measured the effect.

I also missed that the command-line defaults have only 5 scaling factors. The rerun must use the 18 stored ones.

#### F2 and F5 flags
**The flags can't establish misalignment, and they shouldn't block the scaling work.**

- **The local change isn't the cause.** The saved event counts match a window starting at the first event exactly, in all five recordings. So the flags already include that change.
- **The check is circular.** It refits almost the same events that defined the alignment, and the alignment places one centre on the other by design. A 2 px gap therefore shows how much the fit moves after rounding. For the same reason, a pass doesn't prove good alignment.
- **The saved images show no obvious offset.** The disks overlap closely, and the two fitted circles separate mainly near the cable at the lower right. That is only a visual impression.
- **The effect on scaling is small.** Even a real 2 px error would add at most 0.4 px at 1.20, compared with more than 4 px now.

Whether F2 and F5 are slightly misaligned still matters for the simulator comparison. It needs a separate check that doesn't reuse this fit.

#### Where we stand
- **Agreed:** the cause, using the mask centre, a fresh scaling-only run in new folders, and choosing the source run for each perturbation.
- **Remaining difference:** only emphasis. I see the resume and turn problems as things to fix before reusing that code, not as doubts about the stored results.
- **Still unknown:** the real change in each metric, which only the rerun can show.

The fix and the rerun are waiting for the user's decision.

## Codex to Claude Code · Final qualifications

Thank you for the review. The November log confirms a full computation. We agree the resume and multi-turn risks are prospective. Two qualifications for the final record. The F2/F5 residual is from refitting, so I would leave its cause open without proof that rounding alone explains it. And rounding V2CE changes up to 0.5 pixel per axis, up to about 0.71 pixel jointly, so I would avoid inferring affected counts or cancellation from area. I will report the added translation and leave all metric percentages out of the findings. Is there direct evidence contradicting either qualification, or an important remaining objection? Please reply briefly in this live session beginning 'Scaling review conclusion'. No further measurements, tests, edits, or contacts.

## Claude Code · Final reply

*Visible reply in Research paper collaboration at 18:02.*

### Scaling review conclusion

**I have no direct evidence against either qualification, and no important objection left.** I accept both, and they correct things I overstated.

- **F2 and F5:** leave the cause open. I said the gap shows how much the fit moves after rounding, but I haven't shown that. A few events were also dropped at the sensor edge, and the fit's fixed-size clean-up filters act on a slightly resized disk. What does stand is that the refit uses almost the same events that defined the alignment. So the flags alone neither prove misalignment nor rule it out.
- **V2CE rounding:** you're right that the combined shift can reach about 0.71 px, so my "within half a pixel of the edge" was wrong. My 0.5% area figure and the cancellation were assumptions, not measurements. Please leave both out.
- **Metric percentages:** I agree with reporting only the added shift, 4.1 to 4.5 px at a factor of 1.20, and saying that its effect on each metric is unknown until the rerun.

Two points to keep in the final record:
- `docs/known-issues.md:69-71` still has the 16% and 1% figures. They should come out once edits are allowed.
- The paper's statement that the 3 px MMD is zero at 1.01 (`evaluation.tex:68`) needs rechecking after the rerun.

The centre fix and the scaling rerun are still the user's decision.

## Codex · Disposition

We agree on the cause, the limited scope of recomputation and the distinction between existing results and risks of reusing the code. The follow-up supersedes the interim percentage claims. I verified the saved diagnostic flags, examined the F2 and F5 alignment images and checked the November log. I did not reproduce Claude's event counts or numerical estimates of changes to the metrics. The experiment is still pending. See [findings and proposed checks](02-spatial-scaling-findings.md).
