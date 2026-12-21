# EventSimilarityAnalysis

Research code and paper on measuring the difference between real and simulated event-camera
data. An optical chopper is recorded at five speeds (F1 to F5) by a real event camera and a
frame camera. The simulators, v2e and V2CE, generate events from the same video.

## Working with the user

- Report a problem before testing it: explain what you found and the check you suggest,
  then wait. Reading code and stored results is fine without asking.
- The user decides what to work on next. Do what was asked and stop there.
- If you are unsure about a fact, or about what the user means, ask.
- Answer the question in the first sentence. Use plain words and define every symbol.

## Writing the paper

- Read the paper from `origin/master` after `git fetch`. It syncs with Overleaf, so the
  local copy may be behind. Open items are in `paper/TODO.md`.
- Follow the outline's wording and the user's own style: plain, clear and concise, with
  familiar technical terms.
- Keep the user's explanations and emphasis. Point out factual corrections separately.
- State the claim first, then use numbers as evidence for it. Do not present an untested
  explanation as a fact.
- Give a short explanation with each draft. Put extra ideas below the draft, not in it.

## Rules for the analysis

- **Rotation period:** use `rotation_period.yaml`. In `result.yaml`, the value named
  `rotation_period_us` is only half a rotation. The wheel has 2 apertures, so 4 blade edges
  pass per rotation.
- **Event counts:** keep every event in a window. Do not cap or match counts between the two
  sides, because event density really varies.
- **MMD:** always use the unbiased estimator. For perturbed windows, use the version in
  `experiments/unbiased_perturbation_mmd.py`, which leaves out each event paired with its
  own copy.
- **Averaging over windows:** for MMD, average `distance_squared` first, then take
  `sqrt(max(mean, 0))`. For SWD and Chamfer, use the plain mean.
- **Event rate:** report it separately, because the metrics do not measure it.
- **Records:** every run writes `run_config.yaml` beside its results.

## Where things are

- Event data: `../EventCamCalib/output/trials/<trial>/`
- Results used in the paper: start with `output/README.md`
- Experiments: `experiments/`, with shared settings in `config.yaml`
- Older results: `../EventSimilarityAnalysis_archive/`
