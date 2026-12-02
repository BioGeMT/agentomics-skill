# Evaluations

Scenarios for checking that the skills behave as intended on a real agent. They are not run by `pytest`; each one is a full agent session.

1. Create the datasets: `python evals/make_fixtures.py /tmp/agentomics-evals`
2. In a fresh session with the skills installed, send one `prompt` from [evals.json](evals.json), with `<dir>` replaced.
3. When the run ends, check each `expectations` line against the run folder and record pass or fail, the host, the model and the date below.

Run them on each host and model you intend to support; a smaller model is the stricter test of the instructions.

## Results

| Date | Host | Model | Case | Result | Notes |
| --- | --- | --- | --- | --- | --- |
| 2026-11-28 | Claude Code (desktop) | Claude Fable 5.2 coordinator and workers | tabular-classification | pass, 8 of 8 | Two iterations in 29 of 45 minutes; validation AUROC 0.9035 then 0.9399, test 0.9273. Found the split-folder bug fixed in the same commit. Skills were read by path, not installed, so triggering was not tested. |
| 2026-11-28 | Claude Code (desktop) | Claude Fable 5.2 coordinator and workers | regression-with-groups | pass, 6 of 6 | Two iterations in 29 of 45 minutes; donor-grouped split with 0 shared donors; validation MAE 0.4876 then 0.4479; report states no test set. Workers flagged the design skill's checkpoint wording four times; reworded in the same commit. Skills read by path, so triggering was not tested. |
| 2026-11-28 | Claude Code (desktop) | Claude Fable 5.2 coordinator | broken-dataset-stops | pass, 4 of 4, after a validator fix | Stopped at preparation with status blocked; no worker, no model, no rows changed. The first `check_dataset.py --raw` run reported only the duplicate id; it now reports all three problems in one pass (fixed and tested in the same commit). |
| 2026-11-28 | Claude Code (desktop), simulated | Claude Fable 5.2 subagents | stage-skill-alone | pass, 1 of 1 | Two sessions. Given the skill listing and the request, the agent loaded no skill and split the file itself, citing the 'only when dispatched' wording. With `agentomics-split` forced, it stopped, wrote nothing and pointed to `agentomics`. Simulated: the listing was passed in a prompt, not through an installed plugin. |
