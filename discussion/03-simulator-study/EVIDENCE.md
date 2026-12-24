# Simulator study · Evidence and source notes

[Back to the plan](PLAN.md) · 23 December 2026 · All numbers are descriptive. This analysis reads stored results. It does not rerun the simulators, calculate new event distances or change the paper.

## Main numbers for drafting

Each row is one recording. “Real” means the within-recording aggregate over adjacent turns. The labels F1–F5 denote increasing nominal aperture frequency. Each metric has its own scale.

| Recording | Real MMD 75 | v2e MMD 75 | V2CE MMD 75 | Real SWD | v2e SWD | V2CE SWD |
|---|---:|---:|---:|---:|---:|---:|
| F1 | 0.0382 | 0.0759 | 0.1827 | 5.55 | 12.50 | 31.48 |
| F2 | 0.0475 | 0.0789 | 0.1710 | 5.86 | 13.24 | 29.00 |
| F3 | 0.0145 | 0.0929 | 0.1714 | 2.49 | 15.02 | 26.90 |
| F4 | 0.0104 | 0.1059 | 0.1698 | 1.96 | 16.29 | 25.26 |
| F5 | 0.0044 | 0.1308 | 0.1914 | 1.33 | 19.08 | 26.64 |

**Why report both?** v2e’s 75 px MMD rises by 72% and its SWD by 53% from F1 to F5. V2CE’s 75 px MMD ends slightly higher than it starts while its SWD ends lower. Both measures show that the difference between the simulators narrows. The ratio of V2CE distance to v2e distance declines from 2.41 to 1.46 in 75 px MMD and 2.52 to 1.40 in SWD. This ratio is optional. The raw values are more useful than normalizing by a very small real reference.

### How much does the ranking depend on a few turns?

Pair **simulator scores with each other** by recording, turn and metric because they use the same 40 real windows. Compare simulator aggregates with the real reference separately. Never subtract an individual adjacent-turn score from a simulator score.

| Metric | Turns with v2e closer | Turns with V2CE closer | Reading |
|---|---:|---:|---|
| MMD, 75 px | 111 | 0 | Primary broad comparison |
| SWD | 111 | 0 | Same ordering, different equivalent angles |
| MMD, 15 px | 111 | 0 | F2 falls below its real reference for v2e |
| MMD, 3 px | 104 | 7 | All seven reversals occur in F1 |
| Chamfer | 111 | 0 | Corroborates the ordering. Its magnitude depends on sampling density. |

Every turn in each of the 25 recording–metric combinations gives the same ordering as its recording aggregate. In F1 at 3 px the ranges are 0.02668–0.02787 for v2e and 0.02075–0.02187 for V2CE. This establishes consistency across turns in that recording only. The 111 turns are nested in five recordings. The five metrics reuse the same events. Counting observations as independent replicates would overstate precision.

[All scores, ranges and descriptive standard deviations](data/distances.csv) · [555 corresponding turn comparisons](data/simulators_by_turn.csv)

### Why F2 is informative

| Metric | Real | v2e | V2CE |
|---|---:|---:|---:|
| MMD, 75 px | 0.04749 | 0.07891 | 0.17099 |
| MMD, 15 px | 0.04585 | 0.03711 | 0.08363 |
| MMD, 3 px | 0.01471 | 0.01484 | 0.01838 |
| SWD | 5.86 | 13.24 | 29.00 |
| Chamfer | 8.45 | 8.23 | 18.22 |

At 75 px the 15 v2e turns span 0.07364–0.08369, above the 14 adjacent-pair scores spanning 0.01390–0.06886. At 15 px they span 0.03602–0.03855, inside the adjacent-pair range of 0.01314–0.06621. The real comparison includes variation in the motor, timing and sensor output. The simulator comparison refers to the same physical moment. The difference in these questions and in their window sampling precludes a pass/fail interpretation. The ranges are descriptive.

## Perturbation references

The columns below are degrees of rotation on the same recording’s measured temporal-offset curve. The real reference is the whole-recording adjacent-turn result. A degree equivalent is the angle giving a comparable score under one specific imposed change.

| Recording | Real MMD 75 | v2e MMD 75 | V2CE MMD 75 | Real SWD | v2e SWD | V2CE SWD |
|---|---:|---:|---:|---:|---:|---:|
| F1 | 0.94° | 3.10° | 9.35° | 0.90° | 4.43° | 19.20° |
| F2 | 1.78° | 3.39° | 8.64° | 1.57° | 4.86° | 16.42° |
| F3 | 0.54° | 4.17° | 8.63° | 0.64° | 5.86° | 13.96° |
| F4 | 0.41° | 4.88° | 8.56° | 0.53° | 6.50° | 12.16° |
| F5 | 0.19° | 6.35° | 9.88° | 0.38° | 7.95° | 13.68° |

- **Use the direct 10° comparison before quoting precise angles.** The measured 10° anchor ranges from 0.19349 to 0.19481 in 75 px MMD, above all five V2CE aggregates (0.16981–0.19140). For SWD the 10° anchor ranges from 22.89 to 23.15, below all five V2CE aggregates (25.26–31.48). This is a convenient measured landmark. The term “below 10°” refers to aggregates only. Individual turns can cross the landmark.
- **How the lookup works.** Use first-turn phase curves from the same recording and metric, on the increasing 0°–45° branch. Interpolate between neighboring measured scores after aggregation. For F2 v2e, 2 + 3 × (0.07891 − 0.05185) / (0.11045 − 0.05185) gives 3.39°. Neighboring real turns and simulator windows use different sampling from the phase sweep. Treat the lookup as an approximate magnitude. Two decimals here allow checking the calculations.
- **Optional bridge to the perturbation study.** At 5° the translation equivalents are 15.24–15.98 px per axis for 75 px MMD and 16.39–16.77 for SWD. The uniform-noise equivalents differ sharply, at 40.56–42.96% and 0.94–0.97% of the original count, respectively. Uniform noise was added across the full sensor. These figures cannot diagnose how much noise either simulator produced.
- **Range limits.** The jitter curve never reaches the target within 16 px per axis for any of the 30 simulator conversions. Report “outside tested range” where flagged. The side-by-side August table suppresses these flags. Omit the provisional scaling field entirely.

[All 30 primary phase lookups, both bracketing scores and the 10° response](data/phase_equivalents.csv) · [Five-degree crosswalk](data/five_degree_crosswalk.csv)

## Event counts and motion

Rates below are total masked events per second, in millions, over each available stream. The next two columns are ratios to the real rate. The frame motion uses the measured period and the 30 fps input. None is inferred from a distance score.

| Recording | Real M/s | v2e M/s | V2CE M/s | v2e / real | V2CE / real | Motion per frame |
|---|---:|---:|---:|---:|---:|---:|
| F1 | 1.46 | 3.90 | 0.075 | 2.67× | 5.15% | 6.12° |
| F2 | 2.70 | 7.48 | 0.168 | 2.77× | 6.22% | 12.00° |
| F3 | 3.89 | 11.21 | 0.260 | 2.88× | 6.68% | 18.06° |
| F4 | 5.01 | 14.92 | 0.349 | 2.98× | 6.97% | 24.11° |
| F5 | 6.05 | 18.41 | 0.437 | 3.04× | 7.22% | 29.91° |

As a check on scope, the ratios of summed counts within the exact December comparison windows are 2.69–3.05× for v2e and 5.16–7.23% for V2CE. These are counts per sampled exposure. They preserve the study’s weighting, including any overlap. Each window contributes once per stream, independent of the number of metrics. The older whole-stream rate CSV lists obsolete V2CE file paths. Its counts and durations agree with the trial conversion records. Use the files identified in the December configuration for future work.

[Rates, window counts, periods and overlap](data/coverage_and_rates.csv)

## V2CE control

An earlier diagnostic uses 40 windows of 5 ms over one rotation beginning at 1 s in F1 and F5. The reference is a real window. The first four conditions use the next real turn at the same nominal phase. The last uses V2CE at the original time. The table gives **median SWD over these windows**, separate from the all-turn means.

| Second input | F1 | F5 |
|---|---:|---:|
| Next real turn | 6.69 | 1.15 |
| Next turn rounded to V2CE grid and mapped back | 6.69 | 1.14 |
| Next turn thinned at random to V2CE count | 10.79 | 3.35 |
| Both operations on the next turn | 9.24 | 3.43 |
| V2CE itself | 29.15 | 26.41 |

The grid-only change is small here. Random thinning increases SWD. The combined control still leaves a large gap. Avoid attributing a fraction of the discrepancy to each operation. The random subsets can differ, and the control cannot reproduce selective event generation, image resizing before inference, or timing differences. This evidence weighs against a simple grid-and-count explanation in two recordings. It does not establish a mechanism for either simulator.

[Control values](data/v2ce_controls.csv) · Original method in `analysis/simulator_checks/v2ce_decomposition.py:33–49,59–106`.

## Measurement and sampling

| Recording | Simulator turns | Windows per simulator | Real pairs | Windows per pair | All real comparisons | Max boundary overlap |
|---|---:|---:|---:|---:|---:|---:|
| F1 | 7 | 280 | 6 | 392 | 2,352 | 3.377 ms |
| F2 | 15 | 600 | 14 | 200 | 2,800 | 4.817 ms |
| F3 | 22 | 880 | 21 | 132 | 2,772 | 0.691 ms |
| F4 | 30 | 1,200 | 29 | 99 | 2,871 | 2.178 ms |
| F5 | 37 | 1,480 | 36 | 80 | 2,880 | 3.836 ms |
| Total | 111 | 4,440 | 106 | — | 13,675 | — |

- Compare each simulator on 40 selected starts per full turn. A start near the end can extend into the following turn. Consecutive turns share some events at the boundary. Use “40 selected windows per turn” and avoid “40 independent, disjoint windows.” The real reference uses all complete windows within each turn. Adjacent pairs also share a turn. Neither design provides independent recording replicates.
- Each window contains all events with polarities pooled and coordinates (x, y, relative time). Time in microseconds is divided by 42. Use the three Gaussian kernel half-similarity distances of 3, 15 and 75 px, SWD of order 2 with 100 directions and seed 0, and Chamfer on the same features.
- **MMD aggregation** uses the mean of the signed squared estimates, truncated to zero only after averaging, followed by the square root. Use the matched-pair correction for the phase perturbation curves. SWD and Chamfer use arithmetic means. Equal window counts within each recording make two-stage averaging equivalent on the proper scale. The five zero real-reference values at 3 px (F3–F5) and 15 px (F4–F5) come from negative mean squared estimates. Do not divide by them or infer perfectly identical turns.
- Use `floor_whole_recording` in the current conversion CSV. In F2, MMD 75 is 0.04749. The single 360° anchor gives 0.06886 and the old turns 1–2 versus turn 0 give 0.09591. These are different references and would change the interpretation.
- **Alignment matters.** Both comparisons use the real events aligned with reference to v2e. A separate ±10 ms timing sweep found minimum median SWD at shifts of +3 to +7 ms across the five recordings. The reported 90% shift ranges include zero in F2, F4 and F5. It does not identify a true simulator delay. The F2 and F5 post-alignment refits exceeded the diagnostic tolerance. Their cause is unresolved. Keep fixed alignment in this section. Avoid a general ranking across cameras or a claim of independently validated alignment.

### What changed since the outline?

The August analysis paired later simulated turns with real turn zero. In F2, v2e MMD 75 changed from 0.10311 to 0.07772 over the same three turns after correcting pairing, then to 0.07891 across all 15. Keep that history as an internal check. Use only the corrected result in the paper. [Pairing comparison](data/pairing_audit_mmd75.csv)

| Earlier wording or number | Draft decision |
|---|---|
| `methodology.tex:145` describes differences between recordings | Use adjacent turns within each recording. The reference contains both motion and camera variation. |
| `outline.tex:299–303` uses a floor and old 5° translations and percentages | Use the descriptive reference and current crosswalk. Keep the 5° translation and added-noise example optional. |
| `outline.tex:311–313` says v2e changes little and SWD corresponds to 6–8° | SWD gives about 4.4–7.9° and MMD 75 about 3.1–6.3°. Both increase at each step. |
| `outline.tex:317–319` discounts resolution and count outright | Limit the claim to the F1/F5 grid and thinning controls. |
| `evaluation.tex` has an empty Example Study | Per `paper/TODO.md`, handle tuning in Discussion as a potential use. Keep a single worked interpretation in Evaluation. |

## Evidence map and reproduction

The repository root on pl10 is `C:\Users\cxm3593\Academic\Workspace\EventSimilarityAnalysis`. The source data are local working files. The GitHub manuscript commit alone does not contain them. The [input manifest](data/sources.csv) gives the exact paths and SHA-256 digests of the tables and configurations consumed by the script.

| Evidence | Source relative to the project |
|---|---|
| Corrected same-time scores | `output/simulator/sim_to_real_distance/all_turns_20261221_193303/` including per-recording `results.csv`, `per_turn.csv`, `summary.csv` and `run_config.yaml` |
| Adjacent real reference | `output/noise_floor/neighbouring_turns_20261002_175852/{per_pair,summary}.csv` |
| Phase curves | SWD from `output/perturbation/temporal_20260923_175125_279651/` and MMD from `output/perturbation/unbiased_perturbation_mmd_20261116_191351/unbiased/`, each followed by `<trial>/temporal_offset/summary.csv` |
| Conversion check | `output/simulator/analysis/unit_conversion_mean/{conversions,rotation_crosswalk}.csv`, 23 Dec snapshot, no spatial scaling fields used |
| Rates and input settings | `output/simulator/event_rate_summary.csv` and `../EventCamCalib/output/trials/<trial>/{result.yaml,v2ce/run_config.yaml}` |
| Resolution and count controls | `output/simulator/analysis/v2ce_decomposition/{per_window.csv,run_config.yaml}` |
| Context only | `output/simulator/analysis/v2e_timing/best_shift.csv`, `docs/sim-to-real-distance-report.md`, `docs/STUDY_INDEX.md`, `paper/TODO.md` |

**What I verified.** The [extraction script](build_evidence.py) checked all 44,400 saved score rows against the sampling design, equal simulator and real start times, unique result keys and the recorded counts. The 1,110 simulator turn scores and all 75 aggregate scores agree with the saved reports. The script reconstructed all 30 broad-measure angle equivalents from the original phase curves. Derived tables include the matched turn rankings and separate rate and control summaries. These checks establish consistency of the supplied outputs. They do not independently validate the original calibration, event extraction or metric implementations.

**To reproduce on pl10**, run the following from the project root, using a new output folder. The first command needs Python 3.10+ and Matplotlib. For just the CSVs, add `--no-figures`. The second command is a separate option to render the figures from this package alone, including on a machine without the original project data.

```powershell
python discussion/03-simulator-study/build_evidence.py . simulator-evidence-rebuild
python discussion/03-simulator-study/figures.py
```

The first command reads archived tables only. The second replaces the local figure previews in this package. If the conversion inputs are updated after the scaling correction, check the manifest and compare only the fields used here.
