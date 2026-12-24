# Simulator study · First-draft plan

**The simulator section can be drafted now.** Its job is to show what a measured discrepancy means. The two simulators give a useful test of that idea. The broad measures agree on which output is closer, but they assign different sizes to the gap. A finer kernel even reverses the ordering in one recording. That is the connection to the perturbation study.

23 December 2026 · Planning notes for `paper/sections/evaluation.tex`, subsection `sec:simulator`. Based on GitHub `origin/master` at `e0d36eb`, the working copy on pl10 and saved results. [Evidence, exact sources and checks](EVIDENCE.md) · [Numerical tables](data/) · [Draft figure A](data/distances.png) · [Draft figure B](data/phase.png)

**Suggested order of work**

- [ ] Use the corrected December distances and a separate row for adjacent real turns.
- [ ] Explain the F1 reversal, the F2 reference and one phase conversion.
- [ ] Keep the resolution and count control short. Move the timing diagnostics to the limitations.
- [ ] Close the section, then finish Discussion and Conclusion while scaling is being reviewed.

## What belongs in the first draft

Organize the comparison around questions so the two simulators stay side by side. Keep the existing comparison setup and use three result headings. Allow roughly 700–900 words, one main figure and one compact figure or table. If space is tight, keep figure A and the direct 10° comparison from figure B.

| Order | Question for the reader | Evidence to use | Decision |
|---|---|---|---|
| 1 | What was held equal? What differed? | Same calibrated video, windows and metrics. Different event rates, generation methods and processing resolutions. | One setup paragraph and two lines on rates. |
| 2 | How far is each simulator from real compared with variation between real turns? | Figure A, panels a–b. Compare each recording with its own real reference. | Main result. Include the changes across F1–F5 here. |
| 3 | Does the answer depend on the metric? | Figure A, panels c–d. F1 changes the simulator ordering. F2 changes how v2e compares to repeatability. | Give each case one specific job. |
| 4 | What controlled change gives a similar score? | Figure B. Work one example, then compare both simulators against the measured phase references. | Main interpretation. End with the limits of the conversion. |
| 5 | Could count and pixel spacing alone produce V2CE’s gap? | Existing F1 and F5 controls. | Short supporting paragraph or move to Discussion. |

### 1. Comparison setup and rates

- There is one **recording** per aperture frequency, F1–F5. Nominal aperture frequencies are 1–5 Hz. The wheel has two apertures. The measured rotation periods are 1.962, 1.000, 0.664, 0.498 and 0.401 s. State the counts of complete turns, 7, 15, 22, 30 and 37.
- Specify the same 30 fps warped video and final disk region. v2e used 1280 × 720, interpolation enabled and a 1 ms timestamp-resolution argument. V2CE used the saved `pano` configuration at 462 × 260 with events mapped back to 1280 × 720. Fine spatial and temporal calibration used v2e as a reference. Limit the comparison to these configurations and this alignment.
- Pair each simulator window with real events at the **same aligned start time**. Retain all events, pool polarities and use the existing 5 ms representation and metrics. For repeatability use real windows one measured revolution apart at the same nominal phase. Report one aggregate per recording. The two sets have different sampling grids. See [how the scores were aggregated](EVIDENCE.md#measurement-and-sampling).
- Report masked event rate separately. v2e produced **2.67–3.04 times** the real rate and V2CE **5.15–7.22%** of it. The comparison windows give essentially the same pattern. A smaller distributional distance does not guarantee that a simulator reproduces the event count.

### 2. Distance and repeatability across recordings

![Across F1 to F5, v2e has smaller 75 px MMD and SWD than V2CE. At 3 px MMD, the ordering reverses in F1. At 15 px MMD the F2 v2e point lies below the adjacent-turn reference.](data/distances.png)

**Figure A · Reading guide.** Points are recording aggregates. Vertical lines span the smallest and largest turn scores for each simulator, or adjacent-pair scores for the real reference. The ranges describe observed variation. They are not confidence intervals. The series are offset slightly within each recording for visibility. MMD is unitless. SWD uses the scaled space–time coordinates. [Vector figure](data/distances.svg) · [Scores and ranges](data/distances.csv)

- **Start with F2, the closest broad-scale case.** At 75 px, maximum mean discrepancy (MMD) is 0.0475 between adjacent real turns, 0.0789 for v2e and 0.1710 for V2CE. Sliced Wasserstein distance (SWD) gives 5.86, 13.24 and 29.00, respectively. The same ordering holds for both measures in all five recordings.
- **Then show how the gap changes.** v2e rises from 0.0759 to 0.1308 in 75 px MMD and from 12.50 to 19.08 in SWD. V2CE has no steady increase. The V2CE minus v2e gap narrows at every step, from 0.1068 to 0.0606 for 75 px MMD and 18.98 to 7.55 for SWD. This adds information beyond the simulator ranking.
- **Keep the trend descriptive.** Wheel motion per frame grows from 6.1° to 29.9°. The difference in v2e scores between F1 and F2 is small relative to their turn ranges. Each speed has a single recording, and motion per window and event density vary together. These data cannot isolate a causal effect of speed or interpolation.

### 3. What changes at finer scales?

**F1 tests whether the choice of metric can change the ranking.** v2e has the smaller distance on every one of 111 corresponding turns for 75 px MMD, 15 px MMD, SWD and Chamfer. With 3 px MMD, V2CE is closer in F1 on **all seven turns**. The recording scores are 0.0213 for V2CE and 0.0274 for v2e. On the other 104 turns v2e is closer. The reversal is reproducible within F1. It cannot establish which model generally preserves fine detail.

**F2 tests what the real reference means.** v2e exceeds the adjacent-turn reference at 75 px yet falls below it at 15 px (0.0371 versus 0.0459) and for Chamfer (8.23 versus 8.45). At 3 px the two values are very close (0.01484 versus 0.01471). This is why the reference describes repeatability. A score below it does not establish equivalence. Avoid a pass/fail cutoff or a ratio to a near-zero reference.

### 4. Interpreting the gap with the perturbation curves

![Equivalent rotation on first-turn phase curves for F1 through F5. All V2CE points fall below 10 degrees for 75 px MMD and above 10 degrees for SWD. Both metrics place every v2e point between 2 and 10 degrees.](data/phase.png)

**Figure B · Reading guide.** Each dot is the phase offset on that recording’s real-event curve giving the same aggregate score. The dashed line marks a measured 10° perturbation. Values are interpolated on the first rising branch. Display precision is for comparison only. [Vector figure](data/phase.svg) · [Bracketing measurements](data/phase_equivalents.csv)

- **One worked example.** For F2, a 2° phase offset gives 0.05185 and 5° gives 0.11045 with 75 px MMD. The v2e score of 0.07891 is about 46% of the way between them. Interpolating in distance gives roughly **3.4°**. The neighboring real turns give 1.8° and V2CE gives 8.6° on that same curve.
- **The strongest comparison needs no interpolation.** In each recording, both broad measures put the adjacent-turn reference below the measured 2° response and v2e between 2° and 10°. V2CE falls **below the 10° response for 75 px MMD and above it for SWD**, in all five recordings. In F5 the MMD margin is just 0.0021. Treat this as a comparison of point estimates.
- **Why the earlier section matters.** The two broad measures agree on ordering while giving different equivalent angles. An equal score under a controlled change gives context for magnitude. It cannot identify a simulator’s actual delay or prove that the error is a rotation. SWD for V2CE is bracketed by 10° and 30°, so emphasize the measured comparison over the exact decimals. The 3 px phase curve flattens early and is unsuitable for a precise angle estimate.

### 5. A targeted check on V2CE

Use the existing [two-recording control](EVIDENCE.md#v2ce-control). After applying V2CE’s pixel grid and randomly reducing the next real turn to V2CE’s count, median SWD is 9.24 in F1 and 3.43 in F5. Actual V2CE gives 29.15 and 26.41 on the same reference windows. The simple transformations leave much of the discrepancy unexplained. They do not test what the model would generate at another resolution or which events it misses. Keep these medians separate from figure A.

## Route to the first complete draft

1. **Draft the simulator subsection now.** Place figure A, add the F2 example and the 10° comparison, then select figure B or a small equivalent-angle table. Use the existing `sec:simulator` and `sec:simulator-setup` anchors. No section-reference links to the two model subheadings or the empty example heading were found in the current paper sources. The optional tuning example belongs in Discussion per `paper/TODO.md`.
2. **Align the surrounding text.** In `methodology.tex:143–145` specify same-time pairing and within-recording repeatability. Keep the real reference as a statistical summary for each recording. Retire the old ranges and “changes little” statement in `outline.tex:299–319`. The root `main.tex` presently includes the outline and paper. Select the manuscript view for review so obsolete claims are not circulated.
3. **Finish Discussion and Conclusion next.** Answer when the broad measures agree, why the F1 reversal matters, and what the F2 reference cannot decide. Bound the conclusions by the alignment choice, one recording per speed, window weighting, pooled polarity, fixed parameters and single scene. Keep parameter tuning as an application proposal unless there is an actual evaluation.
4. **Integrate the scaling correction separately.** Refresh the perturbation scaling figure and affected numbers when available. None of the main evidence above uses the scaling column. Keep it out of this section. Fill remaining setup details, reconcile the introduction with the results, write the abstract last and check the compiled manuscript.
5. **Stop expanding scope for this draft.** The all-pairs drift study, tuning sweep, extra simulators and new recordings can wait. Independent alignment checks or repeated recordings become necessary for stronger claims about model superiority or causation. If space is limited, cut the auxiliary conversions and timing diagnostics before cutting the F1 exception or the 10° comparison.
