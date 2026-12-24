# Spatial scaling · Review findings

**Correct the center before using the scaling results.** The measured simulator distances and the rotation equivalents can stay. This error enters when scaling is used to create an artificial change to the real data.

[Read both reviews and the challenge to the initial estimates](02-spatial-scaling-review.md)

## How the error got in

The term “real” was doing two jobs. It identified which camera recorded the events and which coordinate system the events occupied before alignment. The real events retain their identity when calibration moves them into the shared image coordinates. Their disk center moves too.

In F1, the loader supplied **(470.58, 375.74)** to events already aligned around **(492.54, 379.77)**. An event exactly at the intended center should stay there under any scale. At 1.20× the code instead moves it **4.39 px right and 0.80 px down**. Every other point gets that same extra displacement. Across the five recordings it is 4.08–4.46 px at 1.20×. At 1.00× both versions give exactly the same point, which explains why a zero-distance identity check passes.

The earliest tracked pairing is in `88187fd` (1 September). The spatial scaling routine inherited it. The archived August simulator configurations already list the earlier center, although their stored rows omit the optional scaling control. Git history alone cannot date the first use. The original unit test checks arithmetic with an injected center. It never exercises the loader. Reproducing earlier scores repeats the same input choice.

## What to prioritize

| Priority | Finding | Decision |
|---|---|---|
| 1 · Observed | `experiments/common.py:92–100` pairs the final real file with its pre-alignment center. | Use `masked_events.mask_ellipse.center` for the final files. Record its frame and source, and check it against the fitted target in the same trial. Keep the formula in `perturbation_methods.py:76–82`. |
| 2 · Before recomputation | The MMD resume path can reuse rows after a source change. Figure and conversion scripts select old directories separately. | Write fresh runs. Select a compatible original and matched-pair MMD result for each perturbation. Check the center, source, settings, sweep and window plan before accepting saved rows. |
| 3 · Before using multiple turns | The MMD reference lookup and deduplication omit the turn, while window numbering restarts each turn. | Include the turn in all keys or reject multi-turn input. The existing perturbation runs used one turn. |

## Where the reviews differed

**We reached agreement after two follow-ups.** Each review started with knowledge of the earlier center issue. We wrote the new assessments separately before comparing them. Claude disclosed that it had worked on the conversion script. The main differences concerned the strength of the evidence.

- **Size of the error.** Claude initially suggested a 16% upper limit and an expected 1% change. I challenged applying either to the metric scores. Claude withdrew the general claim. Those percentages in `docs/known-issues.md:69–71` should come out. The response of each metric is unknown. Recheck especially the paper's claim that 3 px MMD gives zero at 1.01×.
- **Stored results.** Claude emphasized that the resume and turn issues are risks for future runs. I checked `output/perturbation/unbiased_perturbation_mmd_20261116_191351/log.txt`. All 30 combinations of recording and perturbation completed with zero reported failures, and all 16,254 scaling comparisons were computed. The scores contain the original pivot mistake. We found no evidence of mixed runs.
- **Separate alignment warnings.** Claude found that F2 and F5 exceeded the diagnostic tolerance of 1.5 px, with residuals of 1.95 and 1.82 px. I verified both flags and inspected the saved images. The two disks largely overlap. A refit on closely related input cannot identify the cause of a residual or independently verify alignment. Claude withdrew its attribution to rounding alone. Investigate separately with an independent feature or a held-out interval before claiming subpixel accuracy.
- **V2CE.** The simulator mask uses fractional coordinates before rounding, while the real mask follows rounding. We agree the order can affect boundary membership. Its impact is unmeasured. It does not change which center belongs in this scaling study.

## Proposed checks and rerun scope

1. Exercise the loader with two deliberately different centers. For example, with source (10, 10) and mask (30, 10), scaling by 1.20 should keep (30, 10) fixed and send (40, 10) to (42, 10). The current code would send those points to (34, 10) and (46, 10). Include contraction, unequal feature divisors, a conflicting mask record and unchanged time and count.
2. Before a full sweep, check one saved window at a non-identity factor. Check that a mismatched source cannot be resumed. Keep the original source and its reproduced scores for comparison.
3. If approved, rerun only scaling for F1–F5 with the original 18 factors and 903 complete windows across the five first turns. Rebuild matched-pair MMD from the corrected source. Compare all five metric curves and verify that the other perturbation rows remain unchanged.
4. Refresh the scaling panel and numerical claims in `paper/sections/evaluation.tex`, and the percentage columns of both tables. If the F1 kernel comparison panel or the exploratory notebook's polar results are needed, update those too. No need to regenerate the simulator streams.

This review used code, history and stored artifacts on pl10. No project tests, experiments, fixes or paper edits were made. The suggested checks above have **not** been run.
