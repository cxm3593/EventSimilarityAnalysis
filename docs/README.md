# Studies

Updated 21 December 2026. Add a row when a study starts, and update its status and answer
when it ends. Results are under `output/`, which is not in git.

**Status:** *planned* (nothing run), *done*, *stopped*, *replaced* (do not use its numbers).

## Simulators against real events

| # | Study | Question | Status | Answer | Where |
|---|---|---|---|---|---|
| 1 | Sim-to-real rerun and drift | How far are v2e and V2CE from real events at the same moment? Do differences between real turns add up? | **Planned**, waiting for approval | | [Doc](sim-to-real-rerun-study.md) |
| 2 | Neighbouring-turn floor | How much do two real turns differ, one turn apart? | Done, Oct 2026 | Mean SWD 5.6, 5.9, 2.5, 2.0 and 1.3 for F1 to F5. F2 varies a lot along the recording | `output/noise_floor/` |
| 3 | v2e timing | Is v2e shifted in time against real? | Done, Sep 2026 | Matches best when shifted 3 to 7 ms. Alignment left unchanged | `output/simulator/analysis/v2e_timing/` |
| 4 | V2CE checks | Do V2CE's low resolution or few events explain its distance? | Done, F1 and F5 | No. Resolution changes nothing, and the event count adds only 2 to 4 to SWD | `output/simulator/analysis/v2ce_*/` |
| 5 | Old simulator comparison | Same as study 1 | **Replaced** by study 1 | Turns 1 and 2 were paired with the wrong real turn ([issue 1](known-issues.md)) | [Report](archive/simulator-section-update-report.md) |

## How the metrics behave

| # | Study | Question | Status | Answer | Where |
|---|---|---|---|---|---|
| 6 | Perturbation study | How does each metric respond to six known changes? | Done, in the paper | SWD and MMD follow changes in space and time. When events are removed, MMD stays near zero, but SWD and Chamfer rise | [Run record](perturbation_rerun_review.md), `output/perturbation/` |
| 7 | Unbiased perturbation MMD | Why is MMD below zero for small perturbations? | Done, in the paper | Each event is compared with its own copy. Leaving these pairs out fixes it | [Doc](unbiased-perturbation-mmd-plan.md), [examples](unbiased-mmd-meeting/) |
| 8 | MMD kernel size | Which kernel size responds most to a perturbation? | Done, F1 only, not in the paper | For jitter, it grows with the jitter range, from 7 px at 2 px to 50 px at 128 px. Translation and scaling were also run but not written up | [Doc](mmd-kernel-jitter-study.md) |
| 9 | MMD sampling noise | How much does MMD vary by chance? | **Stopped** after a small trial | Not needed, because translation, scaling and jitter have no such noise | [Doc](mmd-sampling-noise-study.md) |
| 10 | Kernel extent | What share of event pairs lies within each kernel's size? | Done, Nov 2026 | Almost none for 3 px, about 1% for 15 px, about 15% for 75 px | `output/kernel_extent/` |
| 11 | SWD projection error | Are 100 random directions enough? | Done, in the paper | The error is about 4% of an SWD value | `output/swd_projection_error/` |

## Other documents

| Document | What it is | Still current? |
|---|---|---|
| [known-issues.md](known-issues.md) | Problems found but not yet resolved | Yes |
| [perturbation_overnight_review.md](perturbation_overnight_review.md) | Record of the first perturbation runs, 21 to 22 September | History |
| [research-remaining.md](research-remaining.md) | To-do list of 23 August. Item 1 has the early finding on drift | History, `paper/TODO.md` is the live list |
| [metric-test-plan.md](metric-test-plan.md), [test-spec.md](test-spec.md), [PROMPT.md](PROMPT.md) | Plan, specification and prompt for the August tests 1 to 4 | History. They still ask for equal event counts, which is no longer the rule |
| [RUNLOG.md](../RUNLOG.md) | Log of the August test runs | History |
| [period-comparison-plan.md](../notebook/period-comparison-plan.md) | Early plan for comparing turns | History |

`output/README.md` maps the result folders used by the paper.
