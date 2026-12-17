# Stage handoffs

## Assignment

The coordinator writes `assignment.md` in the attempt directory and supplies: stage/iteration/attempt; concrete task from the accepted plan; stage file path (`<skill root>/stages/<stage>.md`); shared `brief.md` path; dataset paths and active split paths; accepted predecessor result paths for this iteration; `lessons.md`; relevant host resources, the Python interpreter and the absolute `validators` path from the brief; the `result.md` template (the field list under Result below, copied in); allowed output/environment paths; remaining allowance and absolute deadline; completion checks; and whether this is a repair. State that the worker performs its assigned stage itself without further delegation, writes only inside its attempt directory, and does not read `reserved/`.

Upstream workers see the structured outputs of earlier stages in the same iteration, not their transcripts. Pass result and artifact paths, not conversation summaries. `evaluate` is not a worker stage — the coordinator runs `scripts/evaluate.py` directly after accepting `infer`.

| Stage | Required predecessors |
| --- | --- |
| plan | brief, prior accepted results/metrics, split history, lessons |
| explore | plan |
| split | plan, exploration, dataset metadata, existing split (later iterations) |
| represent | plan, exploration, split |
| design-model | plan, exploration, split, representation |
| train | plan, split, representation, design |
| infer | plan, split, representation, train result and artifacts, label map |
| analyze | exploration, split, evaluation predictions (`eval_predictions_validation.csv`) and `metrics.json`, validation labels |

## Result

The worker writes `result.md` inside the attempt directory even on failure, with actual values for:

- Stage, iteration and attempt.
- Status: success, failed or blocked; reason.
- The stage's named output fields from its stage file.
- Input artifact paths used.
- Output artifact paths produced (plus `labels.csv` SHA-256s for `split`).
- Environment and actual commands/exits/log paths; say none for a text-only stage.
- Checks: criterion, observation, evidence locator and pass/fail/not-run.
- Start/end UTC, elapsed resources and provider cost if measurable, otherwise unknown.
- Assumptions, unresolved issues and next action.

Return a concise status plus the result path. A plan's logic check is not execution evidence. Every number needs a generated script/command and saved output supporting it. Never include credentials or unnecessary raw sample data in summaries.

## Acceptance

The coordinator reads the result and its evidence before acceptance and reruns the stage's key executable check itself where the stage file names one. Reject invented metrics, missing output files, mismatched input identity or a broken interface. Give one precise repair if feasible: use a new attempt directory, preserve the failed attempt and keep the original deadline. Missing data/access/tools is blocked, not a reason for repeated retries.

A failed split, representation, design, training, inference or evaluation after its repair (if applicable) fails the iteration. A failed prediction analysis is recorded as unavailable and the iteration remains eligible. Accepted result paths go into `state.md`. Changed source data invalidates dependent results.
